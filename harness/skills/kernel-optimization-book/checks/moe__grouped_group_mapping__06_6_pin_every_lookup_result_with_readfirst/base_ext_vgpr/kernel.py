"""MXFP4 fused MoE for 16x16-preshuffled weights at 88 to 320 tokens (513 experts, hidden 4096, inter 512, top-11)
in two FlyDSL launches. Stage 1 sorts the routes into 16-row expert blocks inside every workgroup, zeroes ``out``,
quantizes the gathered hidden rows to MXFP4 and runs the SiLU-gated gate/up GEMM, writing an MXFP4 intermediate (at
the token counts in ``_PAIR`` one workgroup multiplies two m-blocks of an expert by each weight tile it streams);
stage 2 runs the down GEMM and adds the routing-weighted rows into ``out`` with bf16 atomics. Other token counts raise.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import ReductionOp, T

# ---- MXFP4 GEMM helpers (buffer descriptors, LDS/global addressing, quantization, scale layouts) ----
from flydsl.expr.typing import T as _a16_x_T
import flydsl.expr as _a16_x_fx
from flydsl._mlir.extras import types as _bo_x_T
from flydsl.expr.meta import dsl_loc_tracing as _bo_x_dsl_loc_tracing
from flydsl._mlir import ir as _bo_x_ir
from flydsl.runtime.device import is_rdna_arch as _bo_x_is_rdna_arch
from flydsl._mlir.dialects import llvm as _bo_x_llvm
from flydsl._mlir.dialects import rocdl as _bo_x_rocdl
from flydsl._mlir.dialects import arith as _bo_x_std_arith
from flydsl.expr.typing import T as _g1_x_T
from flydsl.expr import arith as _g1_x_arith
import flydsl.expr as _g1_x_fx
from flydsl._mlir.dialects import llvm as _g1_x_llvm
from flydsl.expr import rocdl as _g1_x_rocdl
import flydsl.expr as _g2_x_fx
from flydsl.expr import rocdl as _g2_x_rocdl
from flydsl.expr.typing import T as _gc_x_T
from flydsl.expr import math as _gc_x_fmath
import flydsl.expr as _gc_x_fx
from flydsl._mlir import ir as _gc_x_ir
from flydsl.expr.arith import ArithValue as _lu_x_ArithValue
from flydsl.expr.typing import T as _lu_x_T
import builtins as _lu_x__builtins
from flydsl.expr import arith as _lu_x_arith
import flydsl.expr as _lu_x_fx
from flydsl._mlir import ir as _lu_x_ir
import re as _lu_x_re


def _bo__get_buffer_flags(arch=None):
    """Get AMD buffer resource descriptor (V#) flags word (bits 127:96).

    Constructs the 32-bit flags field for rocdl.make.buffer.rsrc, following the
    same logic as LLVM's AMDGPUToROCDL makeBufferRsrc():
      https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/AMDGPUToROCDL/AMDGPUToROCDL.cpp

    Bit layout (common to all architectures):
      bits [11:0]  - DST_SEL: ignored by raw buffer intrinsics
      bits [14:12] - DATA_FORMAT: must be nonzero, 7 = float
      bits [18:15] - NUM_FORMAT:  must be nonzero, 4 = 32-bit
      bit  [19]    - In nested heap (0)
      bit  [20]    - Behavior on unmap (0 = return 0 / ignore)
      bits [22:21] - Index stride for swizzles (0)
      bit  [23]    - Add thread ID (0)
      bit  [24]    - Reserved: must be 1 on RDNA, 0 on CDNA
      bits [26:25] - Reserved (0)
      bit  [27]    - Non-volatile (CDNA only, 0)
      bits [29:28] - OOB_SELECT (RDNA only): 0=structured, 2=none, 3=check offset
      bits [31:30] - Type (must be 0)

    CDNA (gfx9xx):    (7 << 12) | (4 << 15)                         = 0x20070
    RDNA (gfx10+):    (7 << 12) | (4 << 15) | (1 << 24) | (2 << 28) = 0x21020070
      - bit 24 set to 1 (required on RDNA)
      - OOB_SELECT=2 (no bounds checking, matching LLVM boundsCheck=false)
    """
    flags = 7 << 12 | 4 << 15
    if _bo_x_is_rdna_arch(arch):
        flags |= 1 << 24
        flags |= 2 << 28
    return flags


def _bo__unwrap_value(value):
    """Recursively unwrap ArithValue or similar wrappers to get the actual MLIR value.

    Handles:
    - FlyDSL ArithValue (has ._value)
    - flyc DSL Numeric like fx.Int32 (has .ir_value() method)
    - flyc ArithValue (is already ir.Value subclass)
    """
    if hasattr(value, 'ir_value') and (not isinstance(value, _bo_x_ir.Value)):
        return value.ir_value()
    max_depth = 10
    depth = 0
    while depth < max_depth and (not isinstance(value, _bo_x_ir.Value)):
        if hasattr(value, '_value'):
            value = value._value
        elif hasattr(value, 'value'):
            value = value.value
        else:
            break
        depth += 1
    return value


@_bo_x_dsl_loc_tracing
def _bo__create_i32_constant(value: int) -> _bo_x_ir.Value:
    """Create i32 constant using standard MLIR arith dialect."""
    i32_type = _bo_x_T.i32()
    if value > 2147483647:
        value = int(value - 2 ** 32)
    attr = _bo_x_ir.IntegerAttr.get(i32_type, value)
    op = _bo_x_std_arith.ConstantOp(i32_type, attr)
    return _bo__unwrap_value(op.result)


def _bo__to_i32_offset(offset: _bo_x_ir.Value) -> _bo_x_ir.Value:
    """Normalize an already-unwrapped offset value to i32.

    Accepts index (index_cast), i32 (as-is), wider ints e.g. i64 (trunc), and
    narrower ints (sign-extend). Lets callers pass fx.Int64 offsets (element or
    byte) without hitting the ``index_cast i64<->i32`` incompatibility.
    """
    ot = offset.type
    if isinstance(ot, _bo_x_ir.IntegerType):
        if ot.width == 32:
            return offset
        if ot.width > 32:
            return _bo__unwrap_value(_bo_x_std_arith.TruncIOp(_bo_x_T.i32(), offset).result)
        return _bo__unwrap_value(_bo_x_std_arith.ExtSIOp(_bo_x_T.i32(), offset).result)
    return _bo__unwrap_value(_bo_x_std_arith.IndexCastOp(_bo_x_T.i32(), offset).result)


@_bo_x_dsl_loc_tracing
def _bo__create_i16_constant(value: int) -> _bo_x_ir.Value:
    """Create i16 constant using standard MLIR arith dialect."""
    i16_type = _bo_x_T.i16()
    attr = _bo_x_ir.IntegerAttr.get(i16_type, value)
    op = _bo_x_std_arith.ConstantOp(i16_type, attr)
    return _bo__unwrap_value(op.result)


@_bo_x_dsl_loc_tracing
def _bo__create_i64_constant(value: int) -> _bo_x_ir.Value:
    """Create i64 constant using standard MLIR arith dialect."""
    i64_type = _bo_x_T.i64()
    attr = _bo_x_ir.IntegerAttr.get(i64_type, value)
    op = _bo_x_std_arith.ConstantOp(i64_type, attr)
    return _bo__unwrap_value(op.result)


@_bo_x_dsl_loc_tracing
def _bo__ptr8_to_v4i32(ptr8_val) -> _bo_x_ir.Value:
    """Reinterpret a buffer resource (!llvm.ptr<8>) as a <4 x i32> vector.

    Required by the scalar ``s.buffer.load`` intrinsic, whose resource operand is
    a v4i32 rather than the opaque buffer pointer used by the vector path.
    """
    i128_ty = _bo_x_ir.IntegerType.get_signless(128)
    v4i32_ty = _bo_x_ir.VectorType.get([4], _bo_x_ir.IntegerType.get_signless(32))
    i128_val = _bo_x_llvm.ptrtoint(i128_ty, _bo__unwrap_value(ptr8_val))
    return _bo_x_llvm.bitcast(v4i32_ty, i128_val)


@_bo_x_dsl_loc_tracing
def _bo_get_element_ptr(base_ptr, byte_offset: int | _bo_x_ir.Value | None=None, static_byte_offset: int=0, elem_type: _bo_x_ir.Type | None=None, no_wrap_flags=None) -> _bo_x_ir.Value:
    """Build an LLVM GEP from a base pointer plus byte offsets."""
    _gep_dynamic_index_sentinel = -2 ** 31
    base_ptr = _bo__unwrap_value(base_ptr)
    if not isinstance(static_byte_offset, int):
        raise TypeError(f'static_byte_offset must be int, got {type(static_byte_offset).__name__}')
    if elem_type is None:
        elem_type = _bo_x_T.i8()
    elif callable(elem_type):
        elem_type = elem_type()
    if byte_offset is None:
        dynamic_indices = []
        raw_constant_indices = [int(static_byte_offset)]
    elif isinstance(byte_offset, int):
        dynamic_indices = []
        raw_constant_indices = [int(byte_offset) + int(static_byte_offset)]
    else:
        offset_val = _bo__unwrap_value(byte_offset)
        if isinstance(offset_val.type, _bo_x_ir.IndexType):
            i64_type = _bo_x_T.i64()
            offset_val = _bo__unwrap_value(_bo_x_std_arith.IndexCastOp(i64_type, offset_val).result)
        elif not isinstance(offset_val.type, _bo_x_ir.IntegerType):
            raise TypeError(f'byte_offset must be int, index, or integer-typed MLIR value; got {offset_val.type}')
        if static_byte_offset != 0:
            static_type = offset_val.type
            static_attr = _bo_x_ir.IntegerAttr.get(static_type, int(static_byte_offset))
            static_const = _bo__unwrap_value(_bo_x_std_arith.ConstantOp(static_type, static_attr).result)
            offset_val = _bo__unwrap_value(_bo_x_std_arith.AddIOp(offset_val, static_const).result)
        dynamic_indices = [offset_val]
        raw_constant_indices = [_gep_dynamic_index_sentinel]
    return _bo_x_llvm.GEPOp(base_ptr.type, base_ptr, dynamic_indices, raw_constant_indices, elem_type, no_wrap_flags).result


@_bo_x_dsl_loc_tracing
def _bo_create_buffer_resource_from_addr(addr_i64: _bo_x_ir.Value, *, num_records_bytes: int | _bo_x_ir.Value | None=None) -> _bo_x_ir.Value:
    """Create AMD buffer resource descriptor from a raw i64 device address.

    Useful when working with runtime pointer arrays (e.g. IPC-mapped addresses
    or device-side pointer tables) where no fly.memref is available.
    The full address is encoded as the buffer base; callers should pass
    byte offset 0 to buffer_load / buffer_store.

    Args:
        addr_i64: Raw 64-bit device address (i64 MLIR value).
        num_records_bytes: Optional buffer size in bytes for hardware OOB checking.

    Returns:
        ROCDL buffer resource descriptor (!llvm.ptr<8>).

    Example:
        >>> rsrc = create_buffer_resource_from_addr(raw_addr_i64)
        >>> data = buffer_load(rsrc, i32_zero, vec_width=4, dtype=T.i32)
    """
    addr_i64 = _bo__unwrap_value(addr_i64)
    ptr_type = _bo_x_ir.Type.parse('!llvm.ptr')
    base_ptr = _bo_x_llvm.IntToPtrOp(ptr_type, addr_i64).result
    flags = _bo__create_i32_constant(_bo__get_buffer_flags())
    stride = _bo__create_i16_constant(0)
    if num_records_bytes is None:
        num_records = _bo__create_i64_constant(4294967295)
    elif isinstance(num_records_bytes, int):
        nbytes = max(0, min(int(num_records_bytes), 4294967295))
        num_records = _bo__create_i64_constant(nbytes)
    else:
        num_records = _bo__unwrap_value(num_records_bytes)
        i64_type = _bo_x_T.i64()
        if not isinstance(num_records.type, _bo_x_ir.IntegerType) or num_records.type.width != 64:
            if isinstance(num_records.type, _bo_x_ir.IndexType):
                num_records = _bo__unwrap_value(_bo_x_std_arith.IndexCastOp(i64_type, num_records).result)
            else:
                num_records = _bo__unwrap_value(_bo_x_std_arith.ExtSIOp(i64_type, num_records).result)
    rsrc_type = _bo_x_ir.Type.parse('!llvm.ptr<8>')
    return _bo_x_rocdl.MakeBufferRsrcOp(rsrc_type, base_ptr, stride, num_records, flags).result


@_bo_x_dsl_loc_tracing
def _bo_buffer_load(rsrc: _bo_x_ir.Value, offset: _bo_x_ir.Value, vec_width: int=4, dtype=None, mask: _bo_x_ir.Value | None=None, cache_modifier: int=0, soffset_bytes: int | _bo_x_ir.Value | None=None, is_scalar: bool=False) -> _bo_x_ir.Value:
    """AMD buffer load operation.

    Load data from global memory using buffer descriptor and offset.
    Uses hardware-level bounds checking and vectorization.

    Args:
        rsrc: Buffer resource descriptor (!llvm.ptr<8>)
        offset: Offset in elements (i32 type)
        vec_width: Vector width (1, 2, or 4)
        dtype: Element data type (None for f32, or ir.F32Type, etc.)
        mask: Optional mask for predicated load (i1 type)
        cache_modifier: Cache control flags (0 for default)
        soffset_bytes: Optional scalar offset (in BYTES) added by the buffer instruction (soffset).
                      Use this to fold small constant deltas into the instruction instead of emitting
                      extra VGPR address arithmetic.
        is_scalar: Emit a uniform/SGPR scalar load (llvm.amdgcn.s.buffer.load) instead of the
                      vector buffer load. Use only for wave-uniform addresses to route through the
                      SMEM cache and land the result directly in SGPRs. Restricted to vec_width 1 or 4;
                      dtype is forced to i32 (the result is raw i32 dwords). mask and soffset_bytes
                      are not supported in this mode and raise ValueError if provided.

    Returns:
        Loaded data (scalar or vector depending on vec_width)

    Example:
        >>> # Load 4xf32
        >>> data = buffer_load(rsrc, offset, vec_width=4)
        >>>
        >>> # Load with mask
        >>> data = buffer_load(rsrc, offset, vec_width=4, mask=valid)
    """
    if is_scalar:
        if vec_width not in (1, 4):
            raise ValueError(f'buffer_load(is_scalar=True): unsupported vec_width={vec_width}')
        if mask is not None or soffset_bytes is not None:
            raise ValueError('buffer_load(is_scalar=True) does not support mask or soffset_bytes')
        dtype = _bo_x_T.i32()
    elif dtype is None:
        dtype = _bo_x_T.f32()
    elif hasattr(dtype, 'ir_type'):
        dtype = dtype.ir_type
    if isinstance(offset, int):
        offset = _bo__create_i32_constant(offset)
    elif hasattr(offset, 'ir_value'):
        offset = offset.ir_value()
    offset = _bo__unwrap_value(offset)
    offset = _bo__to_i32_offset(offset)
    element_bytes = dtype.width // 8
    bytes_const = _bo__create_i32_constant(element_bytes)
    op = _bo_x_std_arith.MulIOp(offset, bytes_const)
    offset = _bo__unwrap_value(op.result)
    if mask is not None:
        mask = _bo__unwrap_value(mask)
        max_offset = _bo__create_i32_constant(2147483647)
        op = _bo_x_std_arith.SelectOp(mask, offset, max_offset)
        offset = _bo__unwrap_value(op.result)
    if vec_width == 1:
        result_type = dtype
    else:
        result_type = _bo_x_ir.VectorType.get([vec_width], dtype)
    if is_scalar:
        rsrc_v4 = _bo__ptr8_to_v4i32(rsrc)
        cache_policy = _bo__create_i32_constant(cache_modifier)
        suffix = 'i32' if vec_width == 1 else 'v4i32'
        return _bo_x_llvm.call_intrinsic(result_type, f'llvm.amdgcn.s.buffer.load.{suffix}', [rsrc_v4, offset, cache_policy], [], [])
    if soffset_bytes is None:
        soffset = _bo__create_i32_constant(0)
    elif isinstance(soffset_bytes, int):
        soffset = _bo__create_i32_constant(soffset_bytes)
    else:
        soffset = _bo__to_i32_offset(_bo__unwrap_value(soffset_bytes))
    aux_attr = _bo_x_ir.IntegerAttr.get(_bo_x_ir.IntegerType.get_signless(32), cache_modifier) if cache_modifier else None
    load_op = _bo_x_rocdl.RawPtrBufferLoadOp(result_type, rsrc, offset, soffset, aux=aux_attr)
    return load_op.result


def _dpp__to_ir(v):
    """Coerce DSL Numeric values to raw MLIR values."""
    from flydsl._mlir import ir as _ir
    from flydsl.expr import arith as _arith_ext
    if isinstance(v, int):
        return _arith_ext.unwrap(_arith_ext.constant(v, type=_ir.IntegerType.get_signless(32)))
    if isinstance(v, float):
        return _arith_ext.unwrap(_arith_ext.constant(v, type=_ir.F32Type.get()))
    if not isinstance(v, _ir.Value) and hasattr(v, 'ir_value'):
        return v.ir_value()
    return v


def _dpp_update_dpp_i32(old, src, dpp_ctrl: int, row_mask: int=15, bank_mask: int=15, bound_ctrl: bool=False, **kw):
    """Wrapper for ``llvm.amdgcn.update.dpp.i32``.

    DPP controls are immediate operands. Common CDNA values:
    280/264 for row xor-8, 276/260 for row xor-4, 78 for xor-2,
    and 177 for xor-1 within a 16-lane row.
    """
    from flydsl._mlir import ir as _ir
    from flydsl._mlir.dialects import llvm as _llvm
    from flydsl.expr import arith as _arith_ext
    from flydsl.expr.typing import T
    return _llvm.call_intrinsic(T.i32, 'llvm.amdgcn.update.dpp.i32', [_dpp__to_ir(old), _dpp__to_ir(src), _arith_ext.unwrap(_arith_ext.constant(dpp_ctrl, type=T.i32)), _arith_ext.unwrap(_arith_ext.constant(row_mask, type=T.i32)), _arith_ext.unwrap(_arith_ext.constant(bank_mask, type=T.i32)), _arith_ext.unwrap(_arith_ext.constant(bound_ctrl, type=_ir.IntegerType.get_signless(1)))], [], [], **kw)


def _lu__wrap(v):
    """Wrap raw ir.Value in ArithValue for operator overloading compatibility."""
    if isinstance(v, _lu_x_ArithValue):
        return v
    if isinstance(v, _lu_x_ir.Value):
        return _lu_x_ArithValue(v)
    return v


def _lu__parse_dim(tok):
    """Parse a single dimension token: '?' -> None, otherwise int."""
    tok = tok.strip()
    return None if tok == '?' else int(tok)


def _lu__parse_layout(ly):
    """Parse '(s0,s1,...):(d0,d1,...)' -> (shapes, strides) as lists (None for '?')."""
    ly_str = str(ly.type) if hasattr(ly, 'type') else str(ly)
    m = _lu_x_re.search('\\(([^)]+)\\):\\(([^)]+)\\)', ly_str)
    if not m:
        return None
    shapes = [_lu__parse_dim(s) for s in m.group(1).split(',')]
    strides = [_lu__parse_dim(s) for s in m.group(2).split(',')]
    return (shapes, strides)


def _lu__has_dynamic_strides(strides):
    """Check if any stride is dynamic (None)."""
    return any((s is None for s in strides))


def _lu_crd2idx(crd, layout):
    """Compute flat index from a coordinate tuple/list.

    For static layouts, computes with plain arith ops.
    For dynamic layouts, falls back to fx.crd2idx with fx.make_coord.
    """
    if not isinstance(crd, (list, tuple)):
        crd = [crd]
    parsed = _lu__parse_layout(layout)
    if parsed is None or _lu__has_dynamic_strides(parsed[1]):
        crd_i32 = []
        for c in crd:
            cv = c
            if isinstance(cv, _lu_x_ArithValue):
                cv = cv.ir_value() if hasattr(cv, 'ir_value') else cv
            if isinstance(cv, _lu_x_ir.Value) and isinstance(cv.type, _lu_x_ir.IndexType):
                cv = _lu_x_arith.index_cast(_lu_x_T.i32, cv)
            crd_i32.append(cv)
        coord_val = _lu_x_fx.make_coord(*crd_i32)
        scalar = _lu_x_fx.get_scalar(_lu_x_fx.crd2idx(coord_val, layout)).ir_value()
        if not isinstance(scalar.type, _lu_x_ir.IndexType):
            scalar = _lu_x_arith.index_cast(_lu_x_T.index, scalar)
        return _lu__wrap(scalar)
    _, strides = parsed
    result = None
    for coord_v, stride_v in _lu_x__builtins.zip(crd, strides):
        if stride_v == 0:
            continue
        term = coord_v if stride_v == 1 else coord_v * _lu_x_arith.index(stride_v)
        result = term if result is None else result + term
    return result if result is not None else _lu_x_arith.index(0)


_gc_kStages = 2


_gc_kBS_stride_k0_dw = 64


def _gc__raw(v):
    if not isinstance(v, _gc_x_ir.Value) and hasattr(v, 'ir_value'):
        return v.ir_value()
    return v


def _gc__lds_ptr3(base_i32, byte_off_i32):
    ptr_ty = _gc_x_fx.PointerType.get(_gc_x_T.i8, _gc_x_fx.AddressSpace.Shared)
    return _gc_x_fx.to_llvm_ptr(_gc_x_fx.inttoptr(ptr_ty, _gc_x_fx.Int64(base_i32 + byte_off_i32)))


def _gc__gep3(base_ptr, byte_off_i32):
    return _bo_get_element_ptr(base_ptr, byte_offset=byte_off_i32, elem_type=_gc_x_T.i8)


def _gc__global_base_ptr1(addr_i64):
    ptr_ty = _gc_x_fx.PointerType.get(_gc_x_T.i8, _gc_x_fx.AddressSpace.Global)
    return _gc_x_fx.to_llvm_ptr(_gc_x_fx.inttoptr(ptr_ty, _gc_x_fx.Int64(addr_i64)))


def _gc__gep1(base_ptr, byte_off_i32):
    return _bo_get_element_ptr(base_ptr, byte_offset=byte_off_i32, elem_type=_gc_x_T.i8)


def _gc__global_ptr1(arg, byte_off_i32):
    return _gc__gep1(_gc__global_base_ptr1(arg), byte_off_i32)


def _gc__buffer_rsrc(addr_i64, num_records_bytes):
    return _bo_create_buffer_resource_from_addr(_gc_x_fx.Int64(addr_i64), num_records_bytes=num_records_bytes)


def _gc__lds_swizzle_mask(row, row_bytes=128):
    """XOR16 swizzle for an FP4 LDS row of `row_bytes`; permutes its 16-byte columns."""
    assert row_bytes in (64, 128), f'unsupported FP4 LDS row width {row_bytes}'
    return (row & _gc_x_fx.Int32(2 * (row_bytes // 16) - 2)) << _gc_x_fx.Int32(3)


def _gc__fabs_f32(x):
    return _gc_x_fmath.absf(x)


def _gc__e8m0_roundup(amax_f32):
    wi = (amax_f32 * _gc_x_fx.Float32(1.0 / 6.0)).bitcast(_gc_x_fx.Int32)
    bexp = (wi + _gc_x_fx.Int32(8388607)).shrui(_gc_x_fx.Int32(23)) & _gc_x_fx.Int32(255)
    lt = _gc_x_fx.Uint32(bexp) < _gc_x_fx.Uint32(254)
    return lt.select(bexp, _gc_x_fx.Int32(254))


def _gc__e8m0_from_amax(amax_f32):
    e8m0 = _gc__e8m0_roundup(amax_f32)
    qscale = (e8m0 << _gc_x_fx.Int32(23)).bitcast(_gc_x_fx.Float32)
    return (e8m0, qscale)


def _gc__umax_i32(a, b):
    is_gt = _gc_x_fx.Uint32(a) > _gc_x_fx.Uint32(b)
    return is_gt.select(a, b)


def _gc__dpp_umax_step(a32, dpp_ctrl):
    swapped = _dpp_update_dpp_i32(a32, a32, dpp_ctrl, 15, 15, True)
    return _gc__umax_i32(a32, _gc_x_fx.Int32(swapped))


def _gc__inline_dpp_quad_amax(a32):
    return _gc__dpp_umax_step(_gc__dpp_umax_step(a32, 177), 78)


def _gc_k_half_for(k):
    return k // 2


def _gc_k_tiles_total_for(k, BK):
    return k // BK


def _gc_kas_c_k1_for(k):
    return k // 32 // 4 // 2


def _gc_kbs_c_k1_for(k):
    return k // 32 // 4 // 2


def _gc_kbs_stride_n0_dw_for(k):
    return _gc_kbs_c_k1_for(k) * 64


def _gc_kas_per_chunk_dw_for(k):
    return _gc_kas_c_k1_for(k) * 64


def _gc_num_n_blocks_for(n, BN):
    return n // BN


def _gc_kbs_c_n1_for(n):
    return n // 16 // 2


def _gc_kbs_per_expert_dw_for(n, k):
    return _gc_kbs_c_n1_for(n) * _gc_kbs_stride_n0_dw_for(k)


def _gc_bq_bytes_for(ne, n, k):
    return ne * n * _gc_k_half_for(k)


def _gc_bscale_bytes_for(ne, n, k):
    return ne * _gc_kbs_per_expert_dw_for(n, k) * 4


def _gc_kmchunks_for(BM):
    return BM // 16


def _gc_lds_acc_bytes_for(rows, BN):
    return rows * BN * 4


def _a16__global_i32_ptr(addr_i64):
    ptr_ty = _a16_x_fx.PointerType.get(_a16_x_T.i32, address_space=_a16_x_fx.AddressSpace.Global, alignment=4)
    return _a16_x_fx.inttoptr(ptr_ty, _a16_x_fx.Int64(addr_i64))


def _a16__global_i32_buffer_view(addr_i64, num_bytes):
    num_bytes_i64 = _a16_x_fx.Int64(num_bytes)
    view = _a16_x_fx.Tensor(_a16_x_fx.make_view(_a16__global_i32_ptr(addr_i64), _a16_x_fx.make_layout(num_bytes_i64 // _a16_x_fx.Int64(4), 1)))
    return _a16_x_fx.rocdl.make_buffer_tensor(view, max_size=False, num_records_bytes=num_bytes_i64)


def _a16__global_i32_buffer_tiles(addr_i64, num_bytes, tile_elems):
    return _a16_x_fx.logical_divide(_a16__global_i32_buffer_view(addr_i64, num_bytes), _a16_x_fx.make_layout(tile_elems, 1))


def _g1__udiv(a, c):
    return _g1_x_fx.Int32(_g1_x_fx.Uint32(a) // _g1_x_fx.Uint32(c))


def _g1__umod(a, c):
    return _g1_x_fx.Int32(_g1_x_fx.Uint32(a) % _g1_x_fx.Uint32(c))


def _g1__global_i32_ptr(addr_i64):
    ptr_ty = _g1_x_fx.PointerType.get(_g1_x_T.i32, address_space=_g1_x_fx.AddressSpace.Global, alignment=4)
    return _g1_x_fx.inttoptr(ptr_ty, _g1_x_fx.Int64(addr_i64))


def _g1__global_i32_at(addr_i64, idx):
    return _g1__global_i32_ptr(addr_i64)[idx]


def _g1__global_i32_load(tiles, idx):
    atom = _g1_x_fx.make_copy_atom(_g1_x_fx.UniversalCopy32b(), _g1_x_fx.Int32)
    reg_lay = _g1_x_fx.make_layout(1, 1)
    r = _g1_x_fx.make_rmem_tensor(reg_lay, _g1_x_fx.Int32)
    _g1_x_fx.copy_atom_call(atom, _g1_x_fx.slice(tiles, (None, idx)), r)
    return r.load()[0]


def _g1__global_scalar_tiles(addr_i64, numeric_cls, num_elems):
    ptr_ty = _g1_x_fx.PointerType.get(numeric_cls.ir_type, address_space=_g1_x_fx.AddressSpace.Global, alignment=numeric_cls.width // 8)
    ptr = _g1_x_fx.inttoptr(ptr_ty, _g1_x_fx.Int64(addr_i64))
    flat = _g1_x_fx.make_view(ptr, _g1_x_fx.make_layout(num_elems, 1))
    return _g1_x_fx.logical_divide(flat, _g1_x_fx.make_layout(1, 1))


def _g1__scalar_store(tiles, idx, value, numeric_cls):
    atom = _g1_x_fx.make_copy_atom(_g1_x_fx.UniversalCopy(numeric_cls.width), numeric_cls)
    reg_lay = _g1_x_fx.make_layout(1, 1)
    r = _g1_x_fx.make_rmem_tensor(reg_lay, numeric_cls)
    r.store(_g1_x_fx.Vector.from_elements([numeric_cls(value)], numeric_cls))
    _g1_x_fx.copy_atom_call(atom, r, _g1_x_fx.slice(tiles, (None, idx)))


def _g1__layout_idx(layout, *coords):
    idx_coords = [_g1_x_fx.Int64(c) for c in coords]
    flat = _lu_crd2idx(idx_coords, layout)
    return _g1_x_fx.Int32(flat)


_g1_LOG2E = 1.4426950408889634


def _g1__silu_mul_batch(gs, us):
    e = [_g1_x_fx.Float32(_g1_x_rocdl.exp2(_g1_x_T.f32, _gc__raw(g * _g1_x_fx.Float32(-_g1_LOG2E)))) for g in gs]
    sig = [_g1_x_fx.Float32(_g1_x_rocdl.rcp(_g1_x_T.f32, _gc__raw(_g1_x_fx.Float32(1.0) + ei))) for ei in e]
    return [gs[i] * sig[i] * us[i] for i in range(len(gs))]


def _g1__pkmax_u16(a_i32, b_i32):
    _v2i16 = _g1_x_T.vec(2, _g1_x_T.i16)
    va = _g1_x_llvm.BitcastOp(_v2i16, _gc__raw(a_i32)).result
    vb = _g1_x_llvm.BitcastOp(_v2i16, _gc__raw(b_i32)).result
    vm = _g1_x_arith.MaxUIOp(va, vb).result
    out = _g1_x_llvm.BitcastOp(_g1_x_T.i32, vm).result
    return _g1_x_fx.Int32(out)


def _g1__inline_e8m0(amax_u16_i32):
    f32 = _g1_x_fx.Float32(_gc__raw((_g1_x_fx.Int32(_gc__raw(amax_u16_i32)) & _g1_x_fx.Int32(65535)) << _g1_x_fx.Int32(16)).bitcast(_g1_x_T.f32))
    return _gc__e8m0_roundup(f32)


def _g1__bm_constants(BM, BN, KH_TILE, K_TILES_TOTAL):
    kAStages = 2 if BM == 128 else 3
    kSubBlocks = 1 if BM < 32 else BM // 32
    kMChunks = _gc_kmchunks_for(BM)
    s_aq_bytes = kAStages * BM * KH_TILE
    s_asc_bytes = kSubBlocks * K_TILES_TOTAL * 256
    lds_acc_bytes = _gc_lds_acc_bytes_for(BM, BN)
    lds_bytes = max(s_aq_bytes + s_asc_bytes, lds_acc_bytes)
    return (kAStages, kSubBlocks, kMChunks, lds_bytes)


def _g2_saq_slot_bytes(BM, KH_TILE):
    return BM * KH_TILE


def _g2_tiling(BM):
    n_load_waves = min(4, BM // 8)
    rows_per_wave = BM // n_load_waves
    return (n_load_waves, rows_per_wave, rows_per_wave // 8)


def _g2__issue_a_load_lds(aq_rsrc, saq_base_i32, slot, kt, car, lane, slot_bytes, lds_row, KH_TILE, k_half):
    lane_mod_8 = lane % _g2_x_fx.Int32(8)
    mask = _gc__lds_swizzle_mask(lds_row + lane // _g2_x_fx.Int32(8))
    voffset = (lane_mod_8 * _g2_x_fx.Int32(16) ^ mask) + car * _g2_x_fx.Int32(k_half)
    off_i32 = _g2_x_fx.Int32(slot * slot_bytes) + lds_row * _g2_x_fx.Int32(KH_TILE)
    lds_ptr = _gc__lds_ptr3(saq_base_i32, off_i32)
    _g2_x_rocdl.raw_ptr_buffer_load_lds(aq_rsrc, lds_ptr, _g2_x_fx.Int32(16), voffset, _g2_x_fx.Int32(kt * KH_TILE), _g2_x_fx.Int32(0), _g2_x_fx.Int32(0))

buffer_load = _bo_buffer_load
_global_i32_buffer_tiles = _a16__global_i32_buffer_tiles
_bm_constants = _g1__bm_constants
_global_i32_at = _g1__global_i32_at
_global_i32_load = _g1__global_i32_load
_global_scalar_tiles = _g1__global_scalar_tiles
_inline_e8m0 = _g1__inline_e8m0
_layout_idx = _g1__layout_idx
_pkmax_u16 = _g1__pkmax_u16
_scalar_store = _g1__scalar_store
_silu_mul_batch = _g1__silu_mul_batch
_udiv = _g1__udiv
_umod = _g1__umod
_issue_a_load_lds = _g2__issue_a_load_lds
saq_slot_bytes = _g2_saq_slot_bytes
tiling = _g2_tiling
_buffer_rsrc = _gc__buffer_rsrc
_e8m0_from_amax = _gc__e8m0_from_amax
_fabs_f32 = _gc__fabs_f32
_gep1 = _gc__gep1
_gep3 = _gc__gep3
_global_base_ptr1 = _gc__global_base_ptr1
_global_ptr1 = _gc__global_ptr1
_inline_dpp_quad_amax = _gc__inline_dpp_quad_amax
_lds_ptr3 = _gc__lds_ptr3
_lds_swizzle_mask = _gc__lds_swizzle_mask
_umax_i32 = _gc__umax_i32
bq_bytes_for = _gc_bq_bytes_for
bscale_bytes_for = _gc_bscale_bytes_for
k_half_for = _gc_k_half_for
k_tiles_total_for = _gc_k_tiles_total_for
kas_per_chunk_dw_for = _gc_kas_per_chunk_dw_for
kbs_per_expert_dw_for = _gc_kbs_per_expert_dw_for
kBS_stride_k0_dw = _gc_kBS_stride_k0_dw
kbs_stride_n0_dw_for = _gc_kbs_stride_n0_dw_for
kStages = _gc_kStages
lds_acc_bytes_for = _gc_lds_acc_bytes_for
num_n_blocks_for = _gc_num_n_blocks_for


_D = 4096  # model dim
_I = 512  # inter dim
_N1 = 2 * _I  # gate + up rows
_TOPK = 11


def _raw(v):
    if not isinstance(v, ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


def _lds(base, off):
    ptr_ty = fx.PointerType.get(T.i8, fx.AddressSpace.Shared)
    return fx.to_llvm_ptr(fx.inttoptr(ptr_ty, fx.Int64(base + off)))


def _lds_add(lb, idx, val):
    """LDS atomic add of ``val`` to the i32 at index ``idx``; returns the old value."""
    return fx.Int32(
        llvm.AtomicRMWOp(
            llvm.AtomicBinOp.add,
            _lds(lb, fx.Int32(idx) * 4),
            _raw(fx.Int32(val)),
            llvm.AtomicOrdering.monotonic,
            syncscope="workgroup",
            alignment=4,
        ).result
    )


_NE = 513
_EPT = (_NE - 1) // 256  # experts per sort thread; the last expert is added on
assert _EPT * 256 + 1 == _NE


# Token counts served by the folded two-launch path (routing sort and ``out`` zeroing folded into stage 1):
# token count -> (stage 1 runs each XCD's tiles as one contiguous run, stage 2 orders its tiles XCD-major).
_FOLD = {n: (True, True) for n in (88, 176, 192, 208, 224, 240, 256, 288, 320)}
# Token counts whose stage 1 runs an expert's m-blocks in pairs, one workgroup streaming the weights once for both.
_PAIR = (320,)
# Stage 1's odd XCDs stream weights about 6% slower than the even ones: at these token counts each even XCD takes
# (8192 + skew) / 65536 of the live tiles and each odd one (8192 - skew) / 65536.
_XSKEW = {n: 240 for n in (176, 192, 208, 224, 240, 256, 288)}
_S2PRIO = (88, 256, 320)  # token counts whose stage-2 workgroups issue their loads at raised priority
_FBM = 16  # rows per expert block
_FBN = 256
_FBK = 256
_ALIGN = 256
_FT = 256  # threads per workgroup
_KZ = 256  # stage-1 workgroups (the highest ids) that zero ``out``
_NXCD = 8
_NT = 2  # buffer cache policy of the streamed weights: nontemporal
_NO_BOUND = 0x7FFFFFF0  # buffer size of operands read only inside their written rows
_HPF = 3  # k-tiles that a hidden-state load runs ahead of its quantization
_TOK_BITS = 24  # a sorted id packs the route's topk slot above its token
_EPI_LANES = _FBN // 8  # lanes per row of the atomic epilogue, two columns per pass
_EPI_ROWS = _FT // _EPI_LANES  # rows per pass of the atomic epilogue
# Stage-1 sort scratch in LDS, in i32 words: expert histogram, wave totals, this block's expert and index within
# it, then the gather rows, sorted ids and routing weights of up to two m-blocks.
_W_CNT = (_NE + 15) // 16 * 16
_W_WT = _W_CNT
_W_MISC = _W_WT + 16
_W_ROWS = _W_MISC + 16
_W_STOK = _W_ROWS + 2 * _FBM
_W_WGT = _W_STOK + 2 * _FBM
_SORT_WORDS = _W_WGT + 2 * _FBM


def _ashr(x, n):
    return fx.Int32(arith.ShRSIOp(_raw(x), _raw(fx.Int32(n))).result)


def _is_eq(a, b):
    """1 when a == b else 0, branch-free (a, b >= 0)."""
    return fx.Int32(0) - _ashr((a ^ b) - fx.Int32(1), 31)


def _lds_i32_tiles(base_ptr, word_off, n_words):
    flat = fx.make_view(
        fx.recast_iter(fx.Int32, fx.add_offset(base_ptr, word_off * 4)),
        fx.make_layout(n_words, 1),
    )
    return fx.logical_divide(flat, fx.make_layout(1, 1))


@flyc.jit
def _gemm1_body_fold(
    lds_raw_ptr,
    sort_lds_ptr,
    e,
    arg_bq,
    arg_bscale,
    arg_aqout,
    arg_ascaleout,
    arg_hidden,
    m_block_idx,
    n_block_idx,
    lane,
    wave,
    i32_ntok,
    head_hook,
    NMB,
):
    """Gate/up GEMM of one (expert m-block, n-block) tile with the gathered activations quantized to MXFP4
    inline; writes silu(gate) * up as MXFP4 with shuffled e8m0 scales. ``head_hook`` runs the sort's rank and
    publish steps once the first weight stages are in flight. With ``NMB`` 2 the tile covers two consecutive
    m-blocks of one expert, both multiplied by each weight k-tile as it streams in."""
    K = _D
    N_OUT = _N1
    BM = _FBM
    BN = _FBN
    BK = _FBK
    KH_TILE = BK // 2
    K_HALF = k_half_for(K)
    KTP = k_tiles_total_for(K, BK)
    kUnroll = KTP - kStages
    kAStages = _bm_constants(BM, BN, KH_TILE, KTP)[0]
    kBS_stride_n0_dw = kbs_stride_n0_dw_for(K)
    kBS_per_expert_dw = kbs_per_expert_dw_for(N_OUT, K)
    NUM_N_BLOCKS = num_n_blocks_for(N_OUT, BN)
    NJ = BN // 64  # 16-column weight tiles per wave: 2 gate, 2 up
    W8 = BN // 8
    NTH = (BN // 2) // 8

    m_row = m_block_idx * fx.Int32(BM)

    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)

    bq_tiles = _global_i32_buffer_tiles(arg_bq, bq_bytes_for(_NE, N_OUT, K), 4)
    bq_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(_NT), fx.Int32)
    bq_reg_lay = fx.make_layout(4, 1)

    bscale_tiles = _global_i32_buffer_tiles(arg_bscale, bscale_bytes_for(_NE, N_OUT, K), 1)
    bscale_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(_NT), fx.Int32)
    bscale_reg_lay = fx.make_layout(1, 1)

    hidden_tiles = _global_i32_buffer_tiles(arg_hidden, fx.Int64(i32_ntok * fx.Int32(K * 2)), 4)
    hidden_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Int32)
    hidden_reg_lay = fx.make_layout(4, 1)

    a_row = wave * fx.Int32(4) + lane_div_16

    N0_HALF = N_OUT // 32
    b_load_s_base = []
    for j in range_constexpr(NJ):
        # n0: this wave's gate column tile; j & 1 picks gate or up.
        g = fx.Int32(j & 1)
        n0 = n_block_idx * fx.Int32(BN // 32) + wave * fx.Int32(BN // 128) + fx.Int32(j >> 1)
        col = (g * fx.Int32(N0_HALF) + n0) * fx.Int32(16)
        v = (e * fx.Int32(N_OUT) + col) * fx.Int32(K_HALF)
        b_load_s_base.append(rocdl.readfirstlane(T.i32, v))

    # A weight-scale dword covers two adjacent column tiles, both owned by this wave.
    np_gate = (n_block_idx * fx.Int32(BN // 32) + wave * fx.Int32(BN // 128)) // fx.Int32(2)
    np_list = [np_gate, np_gate + fx.Int32(N_OUT // 64)]
    b_scale_s_base, b_scale_s_base_hi = [], []
    for mw in range_constexpr(2):
        base = (e * fx.Int32(kBS_per_expert_dw) + np_list[mw] * fx.Int32(kBS_stride_n0_dw)) * fx.Int32(4)
        base = rocdl.readfirstlane(T.i32, base)
        b_scale_s_base.append(base)
        b_scale_s_base_hi.append(base + fx.Int32(16 * kBS_stride_k0_dw * 4))

    accm = [[None] * NJ for _ in range(NMB)]
    AQ_BYTES = kAStages * BM * KH_TILE
    ASC_BYTES = KTP * 256
    b = [[[None, None] for _ in range(NJ)] for _ in range(kStages)]
    b_scale_v = [[None, None] for _ in range(kStages)]

    # LDS: kAStages quantized A tiles, then the A scales of every k-tile; reused as the f32 accumulator.
    s_aq_i32_flat = fx.make_view(
        fx.recast_iter(fx.Int32, lds_raw_ptr),
        fx.make_layout(NMB * AQ_BYTES // 4, 1),
    )
    s_aq_i32x4_tiles = fx.logical_divide(s_aq_i32_flat, fx.make_layout(4, 1))
    s_aq_i32x1_tiles = fx.logical_divide(s_aq_i32_flat, fx.make_layout(1, 1))
    i32x4_copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    i32x4_reg_lay = fx.make_layout(4, 1)

    def _lds_i32x4_load(tile_idx):
        r = fx.make_rmem_tensor(i32x4_reg_lay, fx.Int32)
        fx.copy_atom_call(i32x4_copy_atom, fx.slice(s_aq_i32x4_tiles, (None, tile_idx)), r)
        return r.load()

    def issue_a_ds_read(slot, mb):
        mask = _lds_swizzle_mask(lane_mod_16)
        a = [None, None]
        for k in range_constexpr(2):
            lds_col = (lane_div_16 * fx.Int32(16) + fx.Int32(k * 64)) ^ mask
            off = fx.Int32(mb * AQ_BYTES + slot * (BM * KH_TILE)) + lane_mod_16 * fx.Int32(KH_TILE) + lds_col
            a[k] = _lds_i32x4_load(off // fx.Int32(16))
        return a

    s_asc_i32_flat = fx.make_view(
        fx.recast_iter(fx.Int32, fx.add_offset(lds_raw_ptr, NMB * AQ_BYTES)),
        fx.make_layout(NMB * KTP * 64, 1),
    )
    asc_i32_tiles = fx.logical_divide(s_asc_i32_flat, fx.make_layout(1, 1))

    def issue_a_scale_ds_read(kt, mb):
        lds_dw = fx.Int32(mb * (ASC_BYTES // 4) + kt * 64) + lane_div_16 * fx.Int32(16) + lane_mod_16
        return _raw(_global_i32_load(asc_i32_tiles, lds_dw))

    lib = lane & fx.Int32(3)
    lane_shr2_and3 = (lane >> fx.Int32(2)) & fx.Int32(3)

    def hidden_load(half, kt, row_token):
        v_voff = row_token * fx.Int32(K * 2) + lane_shr2_and3 * fx.Int32(64) + lib * fx.Int32(16)
        s_soff = rocdl.readfirstlane(T.i32, fx.Int32(kt * (BK * 2) + half * BK))
        r = fx.make_rmem_tensor(hidden_reg_lay, fx.Int32)
        fx.copy(
            hidden_copy_atom,
            fx.slice(hidden_tiles, (None, v_voff // fx.Int32(16))),
            r,
            soffset=s_soff // fx.Int32(4),
        )
        return r.load()

    def hidden_loads(kt, row_token):
        return [hidden_load(0, kt, row_token), hidden_load(1, kt, row_token)]

    def quantize_tile(h_v, slot, kt, mb):
        """A k-tile of bf16 activations, both halves of it, to MXFP4 in LDS slot ``slot`` and its scales."""
        h_dw = [[fx.Int32(_raw(h[j])) for j in range_constexpr(4)] for h in h_v]
        a = []
        for i in range_constexpr(2):
            hm = [h_dw[i][j] & fx.Int32(0x7FFF7FFF) for j in range_constexpr(4)]
            m0123 = _pkmax_u16(_pkmax_u16(hm[0], hm[1]), _pkmax_u16(hm[2], hm[3]))
            lo = m0123 & fx.Int32(0xFFFF)
            hi = m0123.shrui(fx.Int32(16)) & fx.Int32(0xFFFF)
            a.append(_inline_dpp_quad_amax(fx.Int32(_raw(_umax_i32(lo, hi)))))
        e8 = [_inline_e8m0(a[i]) for i in range_constexpr(2)]
        mask = _lds_swizzle_mask(a_row)
        scale_accum = fx.Int32(0)
        for i in range_constexpr(2):
            qs_raw = _raw(fx.Float32(_raw(e8[i] << fx.Int32(23)).bitcast(T.f32)))
            pk = _raw(fx.Int32(0))
            for j in range_constexpr(4):
                src_bf16x2 = _raw(fx.Vector.from_elements([h_dw[i][j]], fx.Int32).bitcast(fx.BFloat16))
                pk = rocdl.cvt_scalef32_pk_fp4_bf16(T.i32, pk, src_bf16x2, qs_raw, j)
            kb_in_kt = fx.Int32(i * 4) + lane_shr2_and3
            off = (
                fx.Int32(mb * AQ_BYTES + slot * (BM * KH_TILE))
                + a_row * fx.Int32(KH_TILE)
                + ((kb_in_kt * fx.Int32(16)) ^ mask)
                + lib * fx.Int32(4)
            )
            _scalar_store(s_aq_i32x1_tiles, off // fx.Int32(4), fx.Int32(pk), fx.Int32)
            scale_accum = scale_accum | (e8[i] << fx.Int32(i * 16))
        lane_tgt = lane_shr2_and3 * fx.Int32(16) + a_row
        off = fx.Int32(mb * ASC_BYTES + kt * 256) + lane_tgt * fx.Int32(4)
        _scalar_store(asc_i32_tiles, off // fx.Int32(4), scale_accum, fx.Int32)

    def issue_b_load_j(b_slot, K_C, j):
        v = (lane_div_16 * fx.Int32(256)) + (lane_mod_16 * fx.Int32(16))
        v = v + fx.Int32(K_C * 2048)
        for half in range_constexpr(2):
            r = fx.make_rmem_tensor(bq_reg_lay, fx.Int32)
            fx.copy(
                bq_copy_atom,
                fx.slice(bq_tiles, (None, (v + fx.Int32(half * 1024)) // fx.Int32(16))),
                r,
                soffset=b_load_s_base[j] // fx.Int32(4),
            )
            b_slot[j][half] = r.load()

    def issue_b_scale_load(bs_slot, K_C):
        v = ((lane_div_16 * fx.Int32(16)) + lane_mod_16) * fx.Int32(4)
        K_C_HI = K_C // 16
        imm = (K_C - K_C_HI * 16) * (kBS_stride_k0_dw * 4)
        for mw in range_constexpr(2):
            s_off = b_scale_s_base[mw] if K_C_HI == 0 else b_scale_s_base_hi[mw]
            r = fx.make_rmem_tensor(bscale_reg_lay, fx.Int32)
            fx.copy(
                bscale_copy_atom,
                fx.slice(bscale_tiles, (None, (v + fx.Int32(imm)) // fx.Int32(4))),
                r,
                soffset=s_off // fx.Int32(4),
            )
            bs_slot[mw] = r.load()[0]

    def issue_b_stage(kc):
        for j in range_constexpr(NJ):
            issue_b_load_j(b[kc], kc, j)
        issue_b_scale_load(b_scale_v[kc], kc)

    zero4 = fx.Vector.filled(4, 0.0, fx.Float32)

    def mfma_cluster(b_slot, a, sa, bs_slot, J, init, mb=0):
        in_b = J // 2
        sb = bs_slot[J % 2]
        acc = zero4 if init else accm[mb][J]
        accm[mb][J] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.f32x4, [a[0], b_slot[J][0], acc, 4, 4, 0, sa, in_b, sb]
        )
        accm[mb][J] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.f32x4, [a[1], b_slot[J][1], accm[mb][J], 4, 4, 2, sa, 2 + in_b, sb]
        )

    # The weight stream needs only the expert id, so it starts before the sort's LDS-only rank and publish steps.
    for kc in range_constexpr(kStages):
        issue_b_stage(kc)
    rocdl.sched_barrier(0)
    head_hook()
    rocdl.sched_barrier(0)
    rows_lds = _lds_i32_tiles(sort_lds_ptr, _W_ROWS, 2 * BM)
    row_token = [_global_i32_load(rows_lds, fx.Int32(mb * BM) + a_row) for mb in range(NMB)]

    def hidden_loads_all(kt):
        return [hidden_loads(kt, row_token[mb]) for mb in range(NMB)]

    def quantize_all(h_all, slot, kt):
        for mb in range_constexpr(NMB):
            quantize_tile(h_all[mb], slot, kt, mb)

    h_pro = [hidden_loads_all(kc) for kc in range(kStages)]
    # A paired tile keeps its two m-blocks' hidden loads one k-tile ahead, so its registers fit two workgroups per CU.
    HPF = _HPF if NMB == 1 else 1
    h_pend = [hidden_loads_all(kStages + d) for d in range(HPF)]
    rocdl.sched_barrier(0)
    for kc in range_constexpr(kStages):
        quantize_all(h_pro[kc], kc, kc)

    for OFFSET in range_constexpr(kUnroll):
        K_C = kStages + OFFSET
        slot_b = OFFSET % kStages
        gpu.barrier()
        a_cur = [issue_a_ds_read(OFFSET % kAStages, mb) for mb in range(NMB)]
        asc_cur = [issue_a_scale_ds_read(OFFSET, mb) for mb in range(NMB)]
        h_v = h_pend[0]
        h_pend = h_pend[1:]
        if const_expr(OFFSET + HPF < kUnroll):
            h_pend = h_pend + [hidden_loads_all(K_C + HPF)]
        rocdl.sched_barrier(0)
        for J in range_constexpr(NJ):
            rocdl.sched_barrier(0)
            rocdl.s_setprio(1)
            for mb in range_constexpr(NMB):
                mfma_cluster(b[slot_b], a_cur[mb], asc_cur[mb], b_scale_v[slot_b], J, init=(OFFSET == 0), mb=mb)
            rocdl.s_setprio(0)
            rocdl.sched_barrier(0)
            issue_b_load_j(b[slot_b], K_C, J)
            rocdl.sched_barrier(0)
        issue_b_scale_load(b_scale_v[slot_b], K_C)
        quantize_all(h_v, K_C % kAStages, K_C)

    for S in range_constexpr(kStages):
        kt = KTP - kStages + S
        gpu.barrier()
        a_cur = [issue_a_ds_read(kt % kAStages, mb) for mb in range(NMB)]
        asc_cur = [issue_a_scale_ds_read(kt, mb) for mb in range(NMB)]
        for J in range_constexpr(NJ):
            for mb in range_constexpr(NMB):
                mfma_cluster(b[kt % kStages], a_cur[mb], asc_cur[mb], b_scale_v[kt % kStages], J, init=False, mb=mb)

    rocdl.s_setprio(3)  # a finishing workgroup frees its slot ahead of the co-resident weight stream
    for mb in range_constexpr(NMB):
        _gemm1_epilogue(lds_raw_ptr, accm[mb], arg_aqout, arg_ascaleout, m_block_idx + fx.Int32(mb), n_block_idx,
                        lane, wave)


@flyc.jit
def _gemm1_epilogue(lds_raw_ptr, accm, arg_aqout, arg_ascaleout, m_block_idx, n_block_idx, lane, wave):
    """silu(gate) * up of one 16-row m-block's accumulators, written as MXFP4 with stage 2's shuffled scales."""
    BM = _FBM
    BN = _FBN
    NJ = BN // 64
    W8 = BN // 8
    NTH = (BN // 2) // 8
    m_row = m_block_idx * fx.Int32(BM)
    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)
    gpu.barrier()

    acc_layout = fx.make_layout((BM, BN), (BN, 1))
    acc_copy_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    acc_reg_lay = fx.make_layout(1, 1)
    acc_flat_tiles = fx.logical_divide(
        fx.make_view(fx.recast_iter(fx.Float32, lds_raw_ptr), fx.make_layout(BM * BN, 1)),
        fx.make_layout(1, 1),
    )

    def acc_store(idx, value):
        r = fx.make_rmem_tensor(acc_reg_lay, fx.Float32)
        r.store(fx.Vector.from_elements([fx.Float32(value)], fx.Float32))
        fx.copy_atom_call(acc_copy_atom, r, fx.slice(acc_flat_tiles, (None, idx)))

    def acc_load(idx):
        r = fx.make_rmem_tensor(acc_reg_lay, fx.Float32)
        fx.copy_atom_call(acc_copy_atom, fx.slice(acc_flat_tiles, (None, idx)), r)
        return r.load()[0]

    row_base = lane_div_16 * fx.Int32(4)
    for J in range_constexpr(NJ):
        col_local = wave * fx.Int32(W8) + fx.Int32((J // 2) * 16) + lane_mod_16
        lds_col = (fx.Int32(BN // 2) + col_local) if J % 2 == 1 else col_local
        vec = fx.Vector(accm[J])
        for v in range_constexpr(4):
            acc_store(_layout_idx(acc_layout, row_base + fx.Int32(v), lds_col), vec[v])
    gpu.barrier()

    tx_i32 = fx.Int32(gpu.thread_id("x"))
    m_lane = tx_i32 // fx.Int32(NTH)
    n_lane = tx_i32 % fx.Int32(NTH)
    wave_grp = n_lane // fx.Int32(4)
    kk = n_lane % fx.Int32(4)

    gate_vs = [None] * 8
    up_vs = [None] * 8
    for ee in range_constexpr(8):
        gate_col = wave_grp * fx.Int32(32) + (fx.Int32(8) * kk + fx.Int32(ee))
        gate_vs[ee] = acc_load(_layout_idx(acc_layout, m_lane, gate_col))
        up_vs[ee] = acc_load(_layout_idx(acc_layout, m_lane, fx.Int32(BN // 2) + gate_col))
    result = _silu_mul_batch(gate_vs, up_vs)

    local_max = _fabs_f32(result[0])
    for ee in range_constexpr(1, 8):
        local_max = local_max.maximumf(_fabs_f32(result[ee]))
    lm_i = _inline_dpp_quad_amax(fx.Int32(_raw(local_max).bitcast(T.i32)))
    e8m0, qscale = _e8m0_from_amax(fx.Float32(_raw(lm_i).bitcast(T.f32)))

    packed = _raw(fx.Int32(0))
    for w in range_constexpr(4):
        packed = rocdl.cvt_scalef32_pk_fp4_f32(
            T.i32, packed, _raw(result[2 * w]), _raw(result[2 * w + 1]), _raw(qscale), w
        )
    k_g2_half = k_half_for(_I)
    byte_pos = n_block_idx * fx.Int32(BN // 4) + wave_grp * fx.Int32(16) + kk * fx.Int32(4)
    store_off = _layout_idx(fx.make_layout((BM, k_g2_half), (k_g2_half, 1)), m_row + m_lane, byte_pos)
    _scalar_store(
        _global_scalar_tiles(arg_aqout, fx.Int32, 1 << 24),
        store_off // fx.Int32(4),
        fx.Int32(packed),
        fx.Int32,
    )

    # (chunk, ku, wave_grp, m_lane) -> dword index of stage 2's shuffled e8m0 scales; the chunk extent is a bound.
    ascaleout_layout = fx.make_layout((1 << 20, 2, 4, 16), (kas_per_chunk_dw_for(_I), 64, 16, 1))
    ascaleout_tiles = _global_scalar_tiles(arg_ascaleout, fx.Int8, 1 << 26)
    if kk == fx.Int32(0):
        grp = n_block_idx * fx.Int32(BN // 64) + wave_grp
        nb_old = grp >> fx.Int32(2)
        wg_old = grp & fx.Int32(3)
        ku = nb_old >> fx.Int32(1)
        ikxdl = nb_old & fx.Int32(1)
        dword_off = _layout_idx(ascaleout_layout, m_block_idx, ku, wg_old, m_lane)
        _scalar_store(ascaleout_tiles, dword_off * fx.Int32(4) + ikxdl * fx.Int32(2), e8m0, fx.Int8)


def _fold_stage1(n_tokens, n_blocks, xcd_contiguous):
    BM = _FBM
    PAIR = n_tokens in _PAIR
    NMBX = 2 if PAIR else 1
    SRB = NMBX * BM  # sort rows this workgroup keeps
    MT = n_tokens * _TOPK
    NREP = (MT + _FT - 1) // _FT
    NNB = num_n_blocks_for(_N1, _FBN)
    GRID = n_blocks * NNB
    NDW = n_tokens * (_D // 2)  # ``out`` in i32 words
    K_Z = min(_KZ, GRID)
    NDW4 = NDW // 4
    assert NDW4 * 4 == NDW
    NREP_Z4 = (NDW4 + K_Z * _FT - 1) // (K_Z * _FT)
    XSKEW = _XSKEW.get(n_tokens, 0)
    # Largest bound at which an even XCD's skewed share still fits the GRID // _NXCD workgroups it has.
    SKEW_MAX = ((GRID // _NXCD - 1) * 65536) // (8192 + XSKEW)
    lds_bytes = _bm_constants(BM, _FBN, _FBK // 2, k_tiles_total_for(_D, _FBK))[3]
    if PAIR:
        kAS0 = _bm_constants(BM, _FBN, _FBK // 2, k_tiles_total_for(_D, _FBK))[0]
        lds_bytes = max(lds_bytes, 2 * (kAS0 * BM * (_FBK // 2) + k_tiles_total_for(_D, _FBK) * 256))

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]
        srt: fx.Array[fx.Uint8, _SORT_WORDS * 4, 16]

    @flyc.kernel(
        name=f"gemm1_a4w4_fold_m{n_tokens}{'_xcd' if xcd_contiguous else ''}{'_pair' if PAIR else ''}", known_block_size=[_FT, 1, 1]
    )
    def gemm1_kernel_fold(
        # The leading kernargs arrive preloaded in SGPRs, so the topk loads that open the head wait on no s_load.
        arg_topk: fx.Int64,
        arg_topkw: fx.Int64,
        arg_moebuf: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_hidden: fx.Int64,
        i32_ntok: fx.Int32,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_aqout: fx.Int64,
        arg_ascaleout: fx.Int64,
        arg_stok: fx.Int64,
        arg_swgt: fx.Int64,
    ):
        rocdl.s_setprio(3)  # the sort head runs ahead of the co-resident workgroup's weight stream
        _smem = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_raw_ptr = _smem.raw.ptr
        sort_ptr = _smem.srt.ptr
        tx_i32 = fx.Int32(gpu.thread_id("x"))
        bx_i32 = fx.Int32(gpu.block_id("x"))
        lane = tx_i32 % fx.Int32(64)
        wave = rocdl.readfirstlane(T.i32, tx_i32 // fx.Int32(64))
        # Keeps these kernarg loads in the entry batch: LLVM would sink each behind the head's tile check.
        pins = [_raw(fx.Int64(arg_bq)), _raw(fx.Int64(arg_bscale)), _raw(fx.Int32(i32_ntok))]
        llvm.InlineAsmOp(None, pins, "", ",".join(["s"] * len(pins)), has_side_effects=True)
        cnt_tiles = _lds_i32_tiles(sort_ptr, 0, _W_CNT)
        wt_tiles = _lds_i32_tiles(sort_ptr, _W_WT, 16)
        mi_tiles = _lds_i32_tiles(sort_ptr, _W_MISC, 16)
        rw_tiles = _lds_i32_tiles(sort_ptr, _W_ROWS, SRB)
        st_tiles = _lds_i32_tiles(sort_ptr, _W_STOK, SRB)
        wg_tiles = _lds_i32_tiles(sort_ptr, _W_WGT, SRB)

        # Every workgroup sorts all routes itself: no grid-wide barrier. Pad routes read expert -1.
        tkw_regs = []
        tk_regs = []
        for r in range_constexpr(NREP):
            i = tx_i32 + fx.Int32(r * _FT)
            m = _ashr(i - fx.Int32(MT), 31)  # -1 iff i < MT
            tk_regs.append((_global_i32_at(arg_topk, i & m), m))
            tkw_regs.append(_global_i32_at(arg_topkw, i & m))
        # The last K_Z workgroups zero ``out`` with 16-byte stores; they are past the live tiles on typical
        # routings.
        zb = bx_i32 - fx.Int32(GRID - K_Z)
        if zb >= fx.Int32(0):
            out_base = _global_base_ptr1(arg_moebuf)
            zero_v = _raw(fx.Vector.filled(4, 0, fx.Int32))
            zt = zb * fx.Int32(_FT) + tx_i32
            for rz in range_constexpr(NREP_Z4):
                zi = zt + fx.Int32(rz * K_Z * _FT)
                if zi < fx.Int32(NDW4):
                    llvm.StoreOp(zero_v, _gep1(out_base, zi * fx.Int32(16)), alignment=16)
        for r in range_constexpr((_W_CNT + _FT - 1) // _FT):
            ci = tx_i32 + fx.Int32(r * _FT)
            if ci < fx.Int32(_W_CNT):
                _scalar_store(cnt_tiles, ci, fx.Int32(0), fx.Int32)
        tk_regs = [(tv & m) | (fx.Int32(-1) ^ m) for (tv, m) in tk_regs]
        gpu.barrier()
        for r in range_constexpr(NREP):
            if tx_i32 + fx.Int32(r * _FT) < fx.Int32(MT):
                _lds_add(fx.Int32(fx.ptrtoint(sort_ptr)), tk_regs[r], 1)
        gpu.barrier()

        def _block_scan(x):
            """Workgroup add-scan: x's inclusive scan within its wave, earlier waves' totals and the wave totals."""
            inc = fx.coop.warp_inclusive_scan(x, ReductionOp.ADD)
            gpu.barrier()
            if lane == fx.Int32(63):
                _scalar_store(wt_tiles, wave, inc, fx.Int32)
            gpu.barrier()
            w0 = _global_i32_load(wt_tiles, fx.Int32(0))
            w1 = _global_i32_load(wt_tiles, fx.Int32(1))
            w2 = _global_i32_load(wt_tiles, fx.Int32(2))
            w3 = _global_i32_load(wt_tiles, fx.Int32(3))
            pref = (
                (w0 & _ashr(fx.Int32(0) - wave, 31))
                + (w1 & _ashr(fx.Int32(1) - wave, 31))
                + (w2 & _ashr(fx.Int32(2) - wave, 31))
            )
            return inc, pref, w0, w1, w2, w3

        # Thread t owns experts _EPT*t .. _EPT*t+_EPT-1 and the last expert is added on: the expert offsets in blocks.
        nb_e = [
            _udiv(_global_i32_load(cnt_tiles, tx_i32 * fx.Int32(_EPT) + fx.Int32(q)) + fx.Int32(BM - 1), BM)
            for q in range_constexpr(_EPT)
        ]
        nb_last = _udiv(_global_i32_load(cnt_tiles, fx.Int32(_NE - 1)) + fx.Int32(BM - 1), BM)
        if const_expr(PAIR):
            # A unit is up to two consecutive m-blocks of one expert; blocks (low 16 bits) and units scan together.
            u_e = [(nb + fx.Int32(1)).shrui(fx.Int32(1)) for nb in nb_e]
            u_last = (nb_last + fx.Int32(1)).shrui(fx.Int32(1))
            nb_a = nb_e[0] + (u_e[0] << fx.Int32(16))
            for q in range_constexpr(1, _EPT):
                nb_a = nb_a + nb_e[q] + (u_e[q] << fx.Int32(16))
            inc, pref, w0, w1, w2, w3 = _block_scan(nb_a)
            t_pk = w0 + w1 + w2 + w3
            e_pk = inc + pref - nb_a
            t_last = t_pk & fx.Int32(0xFFFF)
            ut_last = t_pk.shrui(fx.Int32(16))
            excl_a = e_pk & fx.Int32(0xFFFF)
            uexcl_a = e_pk.shrui(fx.Int32(16))
            gpu.barrier()
            total_m_blocks = t_last + nb_last
            bound = (ut_last + u_last) * fx.Int32(NNB)
        else:
            nb_a = nb_e[0]
            for q in range_constexpr(1, _EPT):
                nb_a = nb_a + nb_e[q]
            inc, pref, w0, w1, w2, w3 = _block_scan(nb_a)
            t_last = w0 + w1 + w2 + w3
            excl_a = inc + pref - nb_a
            gpu.barrier()
            total_m_blocks = t_last + nb_last
            bound = total_m_blocks * fx.Int32(NNB)

        if const_expr(xcd_contiguous):
            # Workgroups go to XCDs round-robin; XCD x runs the x-th contiguous run of the live tiles.
            xc = _umod(bx_i32, _NXCD)
            xl = _udiv(bx_i32, _NXCD)
            xr = _umod(bound, _NXCD)
            tile_eq = xc * _udiv(bound, _NXCD) + fx.Int32(arith.minsi(_raw(xc), _raw(xr))) + xl
            live_eq = _ashr(bx_i32 - bound, 31)
            if const_expr(XSKEW > 0):
                # Odd XCDs stream weights slower: even XCDs take (8192 + XSKEW) / 65536 of the tiles each, odd ones
                # (8192 - XSKEW) / 65536. Used only while every XCD has workgroups enough for its share.
                xs0 = (bound * (xc * fx.Int32(8192) + (xc & fx.Int32(1)) * fx.Int32(XSKEW))).shrui(fx.Int32(16))
                xc1 = xc + fx.Int32(1)
                xs1 = (bound * (xc1 * fx.Int32(8192) + (xc1 & fx.Int32(1)) * fx.Int32(XSKEW))).shrui(fx.Int32(16))
                sk_m = _ashr(bound - fx.Int32(SKEW_MAX + 1), 31)  # -1 iff the skewed split fits
                tile = ((xs0 + xl) & sk_m) | (tile_eq & (fx.Int32(-1) ^ sk_m))
                live_m = (_ashr(xl - (xs1 - xs0), 31) & sk_m) | (live_eq & (fx.Int32(-1) ^ sk_m))
            else:
                tile = tile_eq
                live_m = live_eq
        else:
            tile = bx_i32
            live_m = _ashr(bx_i32 - bound, 31)
        if live_m < fx.Int32(0):
            nbi = tile % fx.Int32(NNB)
            if const_expr(PAIR):
                unit = tile // fx.Int32(NNB)
                lo_q = excl_a
                ulo_q = uexcl_a
                for q in range_constexpr(_EPT):
                    if unit >= ulo_q:
                        if unit < ulo_q + u_e[q]:
                            loc = (unit - ulo_q) * fx.Int32(2)
                            _scalar_store(mi_tiles, fx.Int32(0), tx_i32 * fx.Int32(_EPT) + fx.Int32(q), fx.Int32)
                            _scalar_store(mi_tiles, fx.Int32(1), loc, fx.Int32)
                            _scalar_store(mi_tiles, fx.Int32(2), lo_q + loc, fx.Int32)
                            nbk = fx.Int32(arith.minsi(_raw(nb_e[q] - loc), _raw(fx.Int32(2))))
                            _scalar_store(mi_tiles, fx.Int32(3), nbk, fx.Int32)
                    lo_q = lo_q + nb_e[q]
                    ulo_q = ulo_q + u_e[q]
                if tx_i32 == fx.Int32(0):
                    if unit >= ut_last:
                        loc = (unit - ut_last) * fx.Int32(2)
                        _scalar_store(mi_tiles, fx.Int32(0), fx.Int32(_NE - 1), fx.Int32)
                        _scalar_store(mi_tiles, fx.Int32(1), loc, fx.Int32)
                        _scalar_store(mi_tiles, fx.Int32(2), t_last + loc, fx.Int32)
                        nbk = fx.Int32(arith.minsi(_raw(nb_last - loc), _raw(fx.Int32(2))))
                        _scalar_store(mi_tiles, fx.Int32(3), nbk, fx.Int32)
            else:
                mbi = tile // fx.Int32(NNB)
                lo_q = excl_a
                for q in range_constexpr(_EPT):
                    if mbi >= lo_q:
                        if mbi < lo_q + nb_e[q]:
                            _scalar_store(mi_tiles, fx.Int32(0), tx_i32 * fx.Int32(_EPT) + fx.Int32(q), fx.Int32)
                            _scalar_store(mi_tiles, fx.Int32(1), mbi - lo_q, fx.Int32)
                    lo_q = lo_q + nb_e[q]
                if tx_i32 == fx.Int32(0):
                    if mbi >= t_last:
                        _scalar_store(mi_tiles, fx.Int32(0), fx.Int32(_NE - 1), fx.Int32)
                        _scalar_store(mi_tiles, fx.Int32(1), mbi - t_last, fx.Int32)
            # Rows past the expert's routes gather token n_tokens: out of bounds, read as zero.
            if tx_i32 < fx.Int32(SRB):
                _scalar_store(rw_tiles, tx_i32, fx.Int32(n_tokens), fx.Int32)
                _scalar_store(st_tiles, tx_i32, fx.Int32(n_tokens), fx.Int32)
                _scalar_store(wg_tiles, tx_i32, fx.Int32(0), fx.Int32)
            gpu.barrier()
            fold_e = rocdl.readfirstlane(T.i32, _raw(_global_i32_load(mi_tiles, fx.Int32(0))))
            lo = _global_i32_load(mi_tiles, fx.Int32(1)) * fx.Int32(BM)
            if const_expr(PAIR):
                mbi = rocdl.readfirstlane(T.i32, _raw(_global_i32_load(mi_tiles, fx.Int32(2))))
                nblk = rocdl.readfirstlane(T.i32, _raw(_global_i32_load(mi_tiles, fx.Int32(3))))
            else:
                nblk = fx.Int32(1)

            def _rank_and_publish():
                # Rank this expert's routes and keep rows [lo, lo + BM).
                base = fx.Int32(0)
                for r in range_constexpr(NREP):
                    i = tx_i32 + fx.Int32(r * _FT)
                    x = _is_eq(tk_regs[r], fold_e)
                    inc2, p2, u0, u1, u2, u3 = _block_scan(x)
                    d = base + p2 + inc2 - x - lo
                    if x == fx.Int32(1):
                        if fx.Uint32(d) < fx.Uint32(SRB):
                            tok = i // fx.Int32(_TOPK)
                            kk = i % fx.Int32(_TOPK)
                            _scalar_store(rw_tiles, d, tok, fx.Int32)
                            _scalar_store(st_tiles, d, tok | (kk << fx.Int32(_TOK_BITS)), fx.Int32)
                            _scalar_store(wg_tiles, d, tkw_regs[r], fx.Int32)
                    base = base + u0 + u1 + u2 + u3
                gpu.barrier()
                # The first n-block's workgroup publishes this m-block's slice of stage 2's sort tables.
                if nbi == fx.Int32(0):
                    stok_g = _global_scalar_tiles(arg_stok, fx.Int32, n_blocks * BM)
                    swgt_g = _global_scalar_tiles(arg_swgt, fx.Int32, n_blocks * BM)
                    seid_g = _global_scalar_tiles(arg_eids, fx.Int32, n_blocks)
                    if tx_i32 < nblk * fx.Int32(BM):
                        sp = mbi * fx.Int32(BM) + tx_i32
                        _scalar_store(stok_g, sp, _global_i32_load(st_tiles, tx_i32), fx.Int32)
                        _scalar_store(swgt_g, sp, _global_i32_load(wg_tiles, tx_i32), fx.Int32)
                    if tx_i32 < nblk:
                        _scalar_store(seid_g, mbi + tx_i32, fold_e, fx.Int32)
                    if tx_i32 == fx.Int32(0):
                        if mbi == fx.Int32(0):
                            nv_g = _global_scalar_tiles(arg_cumsum, fx.Int32, 2)
                            _scalar_store(nv_g, fx.Int32(0), total_m_blocks * fx.Int32(BM), fx.Int32)
                            _scalar_store(nv_g, fx.Int32(1), fx.Int32(n_tokens), fx.Int32)

            def _body(nmb):
                _gemm1_body_fold(
                    lds_raw_ptr,
                    sort_ptr,
                    fold_e,
                    arg_bq,
                    arg_bscale,
                    arg_aqout,
                    arg_ascaleout,
                    arg_hidden,
                    mbi,
                    nbi,
                    lane,
                    wave,
                    i32_ntok,
                    _rank_and_publish,
                    nmb,
                )

            if const_expr(PAIR):
                if nblk == fx.Int32(2):
                    _body(2)
                if nblk == fx.Int32(1):
                    _body(1)
            else:
                _body(1)

    @flyc.jit
    def launch_gemm1_fold(
        arg_topk: fx.Int64,
        arg_topkw: fx.Int64,
        arg_moebuf: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_hidden: fx.Int64,
        i32_ntok: fx.Int32,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_aqout: fx.Int64,
        arg_ascaleout: fx.Int64,
        arg_stok: fx.Int64,
        arg_swgt: fx.Int64,
        i32_grid: fx.Int32,
        stream: fx.Stream,
    ):
        gemm1_kernel_fold(
            arg_topk,
            arg_topkw,
            arg_moebuf,
            arg_bq,
            arg_bscale,
            arg_hidden,
            i32_ntok,
            arg_eids,
            arg_cumsum,
            arg_aqout,
            arg_ascaleout,
            arg_stok,
            arg_swgt,
        ).launch(grid=(fx.Int64(i32_grid), 1, 1), block=(_FT, 1, 1), stream=stream)

    launch_gemm1_fold.compile_hints["llvm_options"] = {"amdgpu-kernarg-preload-count": 16}
    return launch_gemm1_fold


def _g2_spart_tile(block_1d_id, M0, N0):
    """Stage 2's (m-block, n-block) for a workgroup id: four interleaved groups, m-blocks walked in pairs."""
    gn = fx.Int32(4)
    n0 = fx.Int32(N0)
    m01c = fx.Int32(2)
    mn = M0 * n0
    group_size = _udiv(mn + gn - fx.Int32(1), gn)
    big_group_num = gn - (group_size * gn - mn)
    group_id_y = _udiv(block_1d_id, gn)
    group_id_x = block_1d_id - group_id_y * gn
    remap_a = group_id_x * group_size + group_id_y
    remap_b = group_id_x * group_size + big_group_num - group_id_x + group_id_y
    remap = (group_id_x <= big_group_num).select(remap_a, remap_b)
    idx_M0 = _udiv(remap, n0)
    idx_N0 = remap - idx_M0 * n0
    M0_full = _udiv(M0, m01c)
    M0_mod = M0 - M0_full * m01c
    M01_adapt = (idx_M0 < (M0 - M0_mod)).select(m01c, M0_mod)
    idx_M00 = _udiv(idx_M0, m01c)
    idx_M01 = idx_M0 - idx_M00 * m01c
    idx_local = idx_N0 + idx_M01 * n0
    N_out = _udiv(idx_local, M01_adapt)
    loc_mod = idx_local - N_out * M01_adapt
    return loc_mod + idx_M00 * m01c, N_out


def _atomic_prefetch(arg_stids, arg_sweights, m_row):
    """This thread's packed sorted ids and routing weights for the epilogue, loaded ahead of the GEMM."""
    m_lane = fx.Int32(gpu.thread_id("x")) // fx.Int32(_EPI_LANES)
    stids_base = _global_base_ptr1(arg_stids)
    sweights_base = _global_base_ptr1(arg_sweights)
    packed = []
    weight = []
    for mr in range_constexpr(_FBM // _EPI_ROWS):
        sorted_pos = m_row + fx.Int32(mr * _EPI_ROWS) + m_lane
        packed.append(llvm.load(T.i32, _gep1(stids_base, sorted_pos * fx.Int32(4)), invariant=True))
        weight.append(llvm.load(T.f32, _gep1(sweights_base, sorted_pos * fx.Int32(4)), invariant=True))
    return packed, weight


@flyc.jit
def _atomic_bf16_epilog(lds_acc_base_i32, accm, arg_out, n_block_idx, wave, lane, i32_M, packed, weight):
    """Rows scaled by their routing weight and added into ``out``, a pair of bf16 columns per atomic add."""
    BN = _FBN
    EPI_PASSES = BN // (2 * _EPI_LANES)
    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)
    lds_base = _lds_ptr3(lds_acc_base_i32, fx.Int32(0))
    tx_i32 = fx.Int32(gpu.thread_id("x"))
    m_lane = tx_i32 // fx.Int32(_EPI_LANES)
    col_start = (tx_i32 % fx.Int32(_EPI_LANES)) * fx.Int32(2)
    out_base = _global_base_ptr1(arg_out)

    row_base = lane_div_16 * fx.Int32(4)
    for J in range_constexpr(4):
        col = wave * fx.Int32(BN // 4) + fx.Int32(J * 16) + lane_mod_16
        vec = fx.Vector(accm[J])
        for v in range_constexpr(4):
            idx = (row_base + fx.Int32(v)) * fx.Int32(BN) + col
            llvm.StoreOp(_raw(vec[v]), _gep3(lds_base, idx * fx.Int32(4)))
    gpu.barrier()
    # Pinning the prefetched ids and weights here keeps LLVM from sinking their loads past the barrier.
    pin_all = [_raw(w) for w in weight] + [_raw(p) for p in packed]
    llvm.InlineAsmOp(None, pin_all, "", ",".join(["v"] * len(pin_all)), has_side_effects=True)

    pk_all = []
    for mr in range_constexpr(_FBM // _EPI_ROWS):
        row_in_block = fx.Int32(mr * _EPI_ROWS) + m_lane
        pk_row = []
        for s in range_constexpr(EPI_PASSES):
            idx0 = row_in_block * fx.Int32(BN) + col_start + fx.Int32(s * 2 * _EPI_LANES)
            v2 = fx.Vector(llvm.load(T.vec(2, T.f32), _gep3(lds_base, idx0 * fx.Int32(4))))
            pk_row.append(
                fx.Vector.from_elements([v2[0] * weight[mr], v2[1] * weight[mr]], fx.Float32).to(fx.BFloat16)
            )
        pk_all.append(pk_row)
    pk_flat = [_raw(pk) for row in pk_all for pk in row]
    llvm.InlineAsmOp(None, pk_flat, "", ",".join(["v"] * len(pk_flat)), has_side_effects=True)

    for mr in range_constexpr(_FBM // _EPI_ROWS):
        token_id = packed[mr] & fx.Int32((1 << _TOK_BITS) - 1)
        if token_id < i32_M:
            row_base_addr = token_id * fx.Int32(_D) + n_block_idx * fx.Int32(BN) + col_start
            for s in range_constexpr(EPI_PASSES):
                llvm.AtomicRMWOp(
                    llvm.AtomicBinOp.fadd,
                    _gep1(out_base, (row_base_addr + fx.Int32(s * 2 * _EPI_LANES)) * fx.Int32(2)),
                    _raw(pk_all[mr][s]),
                    llvm.AtomicOrdering.monotonic,
                    syncscope="agent",
                    alignment=4,
                )


@flyc.jit
def _gemm2_body(
    lds_raw_ptr,
    arg_ascale,
    arg_bq,
    arg_bscale,
    arg_stids,
    arg_sweights,
    i32_M,
    arg_out,
    m_block_idx,
    n_block_idx,
    lane,
    wave,
    e,
    PRIO,
):
    """Down GEMM of one (m-block, n-block) tile over the whole inter dim, every k-tile's A already in LDS."""
    BM = _FBM
    BN = _FBN
    KH_TILE = _FBK // 2
    KT = k_tiles_total_for(_I, _FBK)
    K_HALF = k_half_for(_I)
    slot_bytes = saq_slot_bytes(BM, KH_TILE)
    kAS_per_chunk_dw = kas_per_chunk_dw_for(_I)
    kBS_stride_n0_dw = kbs_stride_n0_dw_for(_I)
    m_row = m_block_idx * fx.Int32(BM)

    ascale_rsrc = _buffer_rsrc(arg_ascale, _NO_BOUND)
    # check variant: the B descriptor's record count is put in a VGPR (same value in every lane, but not provably uniform)
    _bq_n = llvm.InlineAsmOp(T.i32, [_raw(fx.Int32(bq_bytes_for(_NE, _D, _I)))], "v_mov_b32 $0, $1", "=v,v", has_side_effects=True).result
    _bq_a = llvm.InlineAsmOp(T.i64, [_raw(fx.Int64(arg_bq))], "v_mov_b64 $0, $1", "=v,v", has_side_effects=True).result
    bq_rsrc = _buffer_rsrc(_bq_a, _bq_n)
    bscale_rsrc = _buffer_rsrc(arg_bscale, bscale_bytes_for(_NE, _D, _I))

    # LDS: the A tiles, then the f32 accumulator.
    saq_base_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))
    lds_acc_base_i32 = saq_base_i32 + fx.Int32(KT * slot_bytes)

    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)

    b_load_s_base = []
    for j in range_constexpr(4):
        v = (
            e * fx.Int32(_D) + n_block_idx * fx.Int32(BN) + wave * fx.Int32(BN // 4) + fx.Int32(j * 16)
        ) * fx.Int32(K_HALF)
        b_load_s_base.append(rocdl.readfirstlane(T.i32, v))

    mni_base = n_block_idx * fx.Int32(BN // 16 // 2) + wave * fx.Int32(BN // 64 // 2)
    b_scale_s_base = []
    for mw in range_constexpr(2):
        v = (
            e * fx.Int32(kbs_per_expert_dw_for(_D, _I))
            + (mni_base + fx.Int32(mw)) * fx.Int32(kBS_stride_n0_dw)
        ) * fx.Int32(4)
        b_scale_s_base.append(rocdl.readfirstlane(T.i32, v))

    a_scale_s_base = rocdl.readfirstlane(T.i32, m_block_idx * fx.Int32(kAS_per_chunk_dw * 4))
    v_voff_scale = ((lane_div_16 * fx.Int32(16)) + lane_mod_16) * fx.Int32(4)

    def load_a_scale_tile(kt):
        return buffer_load(
            ascale_rsrc,
            (v_voff_scale + fx.Int32(kt * 256)) // fx.Int32(4),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=0,
            soffset_bytes=a_scale_s_base,
        )

    def load_b_scale_tile(kt):
        out = [None, None]
        for mw in range_constexpr(2):
            out[mw] = buffer_load(
                bscale_rsrc,
                (v_voff_scale + fx.Int32(kt * (kBS_stride_k0_dw * 4))) // fx.Int32(4),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=_NT,
                soffset_bytes=b_scale_s_base[mw],
            )
        return out

    def load_b_tile(kt):
        v_voff_b = (lane_div_16 * fx.Int32(256)) + (lane_mod_16 * fx.Int32(16)) + fx.Int32(kt * 2048)
        out = [[None, None] for _ in range(4)]
        for j in range_constexpr(4):
            for half in range_constexpr(2):
                frag = buffer_load(
                    bq_rsrc,
                    (v_voff_b + fx.Int32(half * 1024)) // fx.Int32(4),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=_NT,
                    soffset_bytes=b_load_s_base[j],
                )
                out[j][half] = fx.Vector(frag)
        return out

    def issue_a_ds_read(slot):
        mask = _lds_swizzle_mask(lane_mod_16)
        base_ptr = _lds_ptr3(saq_base_i32, fx.Int32(0))
        a = [None, None]
        for k in range_constexpr(2):
            lds_col = (lane_div_16 * fx.Int32(16) + fx.Int32(k * 64)) ^ mask
            byte_off = fx.Int32(slot * slot_bytes) + lane_mod_16 * fx.Int32(KH_TILE) + lds_col
            a[k] = llvm.load(T.vec(4, T.i32), _gep3(base_ptr, byte_off))
        return a

    zero4 = fx.Vector.filled(4, 0.0, fx.Float32)
    accm = [None] * 4

    def mfma_cluster(b_tile, a, sa, b_scale_slot, init):
        for J in range_constexpr(4):
            in_b = J % 2
            sb = b_scale_slot[J // 2]
            acc = zero4 if init else accm[J]
            accm[J] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                T.f32x4, [a[0], b_tile[J][0], acc, 4, 4, 0, sa, in_b, sb]
            )
            accm[J] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                T.f32x4, [a[1], b_tile[J][1], accm[J], 4, 4, 2, sa, 2 + in_b, sb]
            )

    a_scale_v = [load_a_scale_tile(kt) for kt in range_constexpr(KT)]
    b_scale_v = [load_b_scale_tile(kt) for kt in range_constexpr(KT)]
    b = [load_b_tile(kt) for kt in range_constexpr(KT)]
    packed, weight = _atomic_prefetch(arg_stids, arg_sweights, m_row)
    if const_expr(PRIO):
        rocdl.s_setprio(0)
    for kt in range_constexpr(KT):
        gpu.barrier()
        mfma_cluster(b[kt], issue_a_ds_read(kt), a_scale_v[kt], b_scale_v[kt], init=(kt == 0))
    _atomic_bf16_epilog(lds_acc_base_i32, accm, arg_out, n_block_idx, wave, lane, i32_M, packed, weight)


@functools.cache
def _fold_stage2(xcd_major, prio):
    BM = _FBM
    KH_TILE = _FBK // 2
    KT = k_tiles_total_for(_I, _FBK)
    K_HALF = k_half_for(_I)
    slot_bytes = saq_slot_bytes(BM, KH_TILE)
    num_n_blocks = num_n_blocks_for(_D, _FBN)
    n_load_waves, rows_per_wave, _ = tiling(BM)

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_acc_bytes_for(BM, _FBN) + KT * slot_bytes, 16]

    @flyc.kernel(name=f"gemm2_a4w4_fold{'_xm' if xcd_major else ''}{'_p' if prio else ''}", known_block_size=[_FT, 1, 1])
    def gemm2_kernel(
        arg_aq: fx.Int64,
        arg_ascale: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        i32_M: fx.Int32,
        arg_out: fx.Int64,
    ):
        tx_i32 = fx.Int32(gpu.thread_id("x"))
        bx_i32 = fx.Int32(gpu.block_id("x"))
        lane = tx_i32 % fx.Int32(64)
        wave = rocdl.readfirstlane(T.i32, tx_i32 // fx.Int32(64))
        if const_expr(prio):
            rocdl.s_setprio(3)  # a starting workgroup issues its loads ahead of the running ones' epilogues
        aq_rsrc = _buffer_rsrc(arg_aq, _NO_BOUND)
        lds_raw_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        saq_base_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))

        def _run_tile(m_block, n_block, e):
            # Every k-tile of the block's A goes to LDS up front, by the waves that own its rows.
            if wave < fx.Int32(n_load_waves):
                lds_row = wave * fx.Int32(rows_per_wave)
                car = m_block * fx.Int32(BM) + lds_row + (lane // fx.Int32(8))
                for slot in range_constexpr(KT):
                    _issue_a_load_lds(
                        aq_rsrc,
                        saq_base_i32,
                        slot,
                        slot,
                        car,
                        lane,
                        slot_bytes,
                        lds_row,
                        KH_TILE=KH_TILE,
                        k_half=K_HALF,
                    )
            rocdl.sched_barrier(0)
            llvm.InlineAsmOp(None, [_raw(e)], "", "s", has_side_effects=True)
            _gemm2_body(
                lds_raw_ptr,
                arg_ascale,
                arg_bq,
                arg_bscale,
                arg_stids,
                arg_sweights,
                i32_M,
                arg_out,
                m_block,
                n_block,
                lane,
                wave,
                e,
                prio,
            )

        if const_expr(xcd_major):
            # Workgroup bx runs on XCD bx % _NXCD, which owns every _NXCD-th m-block and walks each one's n-blocks
            # in turn, so an m-block's activations are read through one L2. The launcher's m-block count must be a
            # multiple of _NXCD for every tile to be covered.
            xm_x = bx_i32 % fx.Int32(_NXCD)
            xm_l = bx_i32 // fx.Int32(_NXCD)
            xm_j = _udiv(xm_l, num_n_blocks)
            xm_n = xm_l - xm_j * fx.Int32(num_n_blocks)
            xm_m = xm_j * fx.Int32(_NXCD) + xm_x
            rows = llvm.load(T.i32, _global_ptr1(arg_cumsum, fx.Int32(0)))
            e = rocdl.readfirstlane(T.i32, llvm.load(T.i32, _global_ptr1(arg_eids, xm_m * fx.Int32(4))))
            rows = rocdl.readfirstlane(T.i32, rows)
            if xm_m * fx.Int32(BM) < rows:
                _run_tile(xm_m, xm_n, e)
        else:
            total_m_blocks = _udiv(llvm.load(T.i32, _global_ptr1(arg_cumsum, fx.Int32(0))), BM)
            if bx_i32 < total_m_blocks * fx.Int32(num_n_blocks):
                sp_m, sp_n = _g2_spart_tile(bx_i32, total_m_blocks, num_n_blocks)
                sp_e = llvm.load(T.i32, _global_ptr1(arg_eids, sp_m * fx.Int32(4)), invariant=True)
                _run_tile(sp_m, sp_n, rocdl.readfirstlane(T.i32, sp_e))

    @flyc.jit
    def launch_gemm2(
        arg_aq: fx.Int64,
        arg_ascale: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        i32_M: fx.Int32,
        arg_out: fx.Int64,
        i32_m_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        gemm2_kernel(
            arg_aq,
            arg_ascale,
            arg_bq,
            arg_bscale,
            arg_eids,
            arg_cumsum,
            arg_stids,
            arg_sweights,
            i32_M,
            arg_out,
        ).launch(
            grid=(fx.Int64(i32_m_blocks) * fx.Int64(num_n_blocks), 1, 1), block=(_FT, 1, 1), stream=stream
        )

    launch_gemm2.compile_hints["llvm_options"] = {
        "enable-post-misched": False,
        "amdgpu-kernarg-preload-count": 16,
    }
    return launch_gemm2


@functools.cache
def _fold_plan(n_tokens):
    """Both launchers, the stage-1 grid, the m-block count and the scratch layout for n_tokens."""
    items = n_tokens * _TOPK
    active = min(_NE, items)
    max_sorted = (items + active * (_FBM - 1) + _FBM - 1) // _FBM * _FBM
    n_blocks = max_sorted // _FBM
    # Stage 2's XCD-major order launches whole groups of _NXCD m-blocks; it reads the expert id of the padding
    # m-blocks (past n_blocks, inside the expert-id slot's alignment) before discarding them.
    xcd_contiguous, xcd_major = _FOLD[n_tokens]
    n_blocks2 = (n_blocks + _NXCD - 1) // _NXCD * _NXCD if xcd_major else n_blocks
    assert n_blocks2 * 4 <= (n_blocks * 4 + _ALIGN - 1) // _ALIGN * _ALIGN
    grid1 = n_blocks * num_n_blocks_for(_N1, _FBN)
    scale_cols = _I // 32
    scale_rows = (max_sorted * 64 + scale_cols - 1) // scale_cols
    scale_rows = (scale_rows + 31) // 32 * 32
    sizes = (
        max_sorted * 4,
        max_sorted * 4,
        n_blocks * 4,
        2 * 4,
        max_sorted * (_I // 2),
        scale_rows * scale_cols,
    )
    offsets = []
    total = 0
    for size in sizes:
        offsets.append(total)
        total += (size + _ALIGN - 1) // _ALIGN * _ALIGN
    stage1 = _fold_stage1(n_tokens, n_blocks, xcd_contiguous)
    return stage1, _fold_stage2(xcd_major, n_tokens in _S2PRIO), grid1, n_blocks2, total, tuple(offsets)


def _launch(launcher, *args):
    """Runs a launcher through its compiled specialization. The first call per launcher (a Point's warm-up) traces,
    compiles and launches with ``flyc.compile``; later calls skip FlyDSL's per-call retrace."""
    compiled = getattr(launcher, "_compiled", None)
    if compiled is not None:
        compiled(*args)
        return
    launcher._compiled = flyc.compile(launcher, *args)


def _fold_run(hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, out):
    n_tokens = hidden_states.shape[0]
    stage1, stage2, grid1, n_blocks2, ws_bytes, offsets = _fold_plan(n_tokens)
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=hidden_states.device)
    base = ws.data_ptr()
    sids, swts, seids, nvalid, inter, iscale = (base + o for o in offsets)
    stream = torch.cuda.current_stream(hidden_states.device).cuda_stream
    _launch(
        stage1,
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        out.data_ptr(),
        w1.data_ptr(),
        w1_scale.data_ptr(),
        hidden_states.data_ptr(),
        n_tokens,
        seids,
        nvalid,
        inter,
        iscale,
        sids,
        swts,
        grid1,
        stream,
    )
    _launch(
        stage2,
        inter,
        iscale,
        w2.data_ptr(),
        w2_scale.data_ptr(),
        seids,
        nvalid,
        sids,
        swts,
        n_tokens,
        out.data_ptr(),
        n_blocks2,
        stream,
    )


def run(
    *,
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    activation,
    quant_type,
    doweight_stage1,
    gate_mode,
    act_quant,
    expert_mask,
    beta,
    linear_beta,
    out_dtype,
    out,
):
    n_tokens = hidden_states.shape[0]
    if n_tokens not in _FOLD:
        raise ValueError(f"n_tokens {n_tokens}: this kernel runs only n_tokens {', '.join(map(str, _FOLD))}")
    _fold_run(hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, out)
