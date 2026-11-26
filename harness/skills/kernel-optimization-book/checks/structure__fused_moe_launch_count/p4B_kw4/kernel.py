"""MXFP4 fused MoE (silu, separated gate/up, per-1x32 e8m0 scales) for model_dim 4096, 513 experts, top-11,
inter_dim 512, built from FlyDSL kernels on gfx950.

Three launches per call, all on the current stream:

1. Routing + activation quant, one launch with no workgroup reading what another writes. Workgroup t
   quantizes token t's bf16 row to fp4 in 1x32 blocks. Every expert workgroup builds the full expert
   histogram in LDS and scans it, then writes its own expert's sorted (slot<<24 | token) ids in token order
   into 32-row expert blocks, their routing weights, each block's expert and the valid-row count. Workgroup t
   writes token t's e8m0 scales to the sorted row of each of its routes, in the tiled layout stage 1 reads.
   Workgroups past the experts zero ``out``.
2. Stage 1: gate/up GEMM over each expert block (fp4 x fp4 MFMA with block scales), SiLU(gate) * up,
   re-quantized to fp4 with sorted scales for stage 2.
3. Stage 2: down GEMM per expert block, times the routing weight, accumulated into ``out`` with bf16 atomics.

The FlyDSL library modules the kernels are built from are inlined below, followed by the launch plan.
"""

import functools
import torch
import flydsl.expr as fx

import types as _types_mod

# ---- inlined: kernels_common ----
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.runtime.device import get_rocm_arch, is_rdna_arch
LOG2E = 1.4426950408889634

def get_warp_size(arch=None):
    """Return the wavefront/warp size for the given GPU architecture.

    CDNA (gfx9xx) uses wave64, RDNA (gfx10xx/gfx11xx/gfx12xx) uses wave32.
    NOTE: we do not defer the gfx12 case to ``flydsl.runtime.device.is_rdna_arch``:
    that helper only matches ``gfx120*`` and so misclassifies gfx1250 (which is
    wave32, RDNA-family) as CDNA, yielding wave64. Building a kernel for wave64
    while gfx1250 dispatches wave32 corrupts every >1-warp-per-block kernel
    (the phantom upper lanes silently drop their work). Classify all gfx10/11/12
    as wave32 directly here so the kernel body matches the wave32 dispatch.
    """
    if arch is None:
        arch = get_rocm_arch()
    arch_l = (arch or '').lower()
    if arch_l.startswith(('gfx10', 'gfx11', 'gfx12')):
        return 32
    return 32 if is_rdna_arch(arch) else 64

def default_f8_type() -> ir.Type:
    """Select the E4M3 f8 type compatible with the current GPU arch.

    - gfx95* (MI350): FP8 E4M3FN (OCP)
    - gfx12*: FP8 E4M3FN (OCP)
    - gfx94* (MI300): FP8 E4M3FNUZ

    Raises ``RuntimeError`` on gfx11* (RDNA3/RDNA3.5): these chips have no
    native FP8 instructions, so FP8 compute would surface as a late LLVM
    "cannot select" error. Fail early with a clear message instead.

    Replaces the ``T.f8`` shortcut removed from ``flydsl.expr.typing`` in
    flydsl 0.3.0 (upstream moved arch-specific FP8 selection into the kernel
    layer); mirrors that helper here for the vendored kernels.
    """
    arch = ''
    try:
        arch = str(get_rocm_arch())
    except Exception:
        arch = ''
    if 'gfx95' in arch or 'gfx12' in arch:
        return fx.Float8E4M3FN.ir_type
    if arch.startswith('gfx11'):
        raise RuntimeError(f'default_f8_type(): no native FP8 support on {arch}; FP8 instructions are available on gfx94*, gfx95*, and gfx12*.')
    return fx.Float8E4M3FNUZ.ir_type

# ---- inlined: buffer_ops ----
import inspect
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.extras import types as _buffer_ops__T
from flydsl.expr.meta import dsl_loc_tracing
from flydsl.runtime.device import is_rdna_arch
_RAW_PTR_BUFFER_AUX_IS_ATTRIBUTE = inspect.signature(fx.rocdl.RawPtrBufferLoadOp).parameters['aux'].kind is inspect.Parameter.KEYWORD_ONLY

def _get_buffer_flags(arch=None):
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
    import os
    if arch is None:
        arch = None
    flags = 7 << 12 | 4 << 15
    if is_rdna_arch(arch):
        flags |= 1 << 24
        flags |= 2 << 28
    return flags
__all__ = ['buffer_load', 'buffer_store', 'create_buffer_resource', 'create_buffer_resource_from_addr', 'get_element_ptr']

def _unwrap_value(value):
    """Recursively unwrap ArithValue or similar wrappers to get the actual MLIR value.

    Handles:
    - FlyDSL ArithValue (has ._value)
    - flyc DSL Numeric like fx.Int32 (has .ir_value() method)
    - flyc ArithValue (is already ir.Value subclass)
    """
    if hasattr(value, 'ir_value') and (not isinstance(value, ir.Value)):
        return value.ir_value()
    max_depth = 10
    depth = 0
    while depth < max_depth and (not isinstance(value, ir.Value)):
        if hasattr(value, '_value'):
            value = value._value
        elif hasattr(value, 'value'):
            value = value.value
        else:
            break
        depth += 1
    return value

@dsl_loc_tracing
def _ptr8_to_v4i32(ptr8_val) -> 'ir.Value':
    """Reinterpret a buffer resource (!llvm.ptr<8>) as a <4 x i32> vector.

    Required by the scalar ``s.buffer.load`` intrinsic, whose resource operand is
    a v4i32 rather than the opaque buffer pointer used by the vector path.
    """
    i128_ty = ir.IntegerType.get_signless(128)
    v4i32_ty = ir.VectorType.get([4], ir.IntegerType.get_signless(32))
    i128_val = llvm.ptrtoint(i128_ty, _unwrap_value(ptr8_val))
    return llvm.bitcast(v4i32_ty, i128_val)

@dsl_loc_tracing
def get_element_ptr(base_ptr, byte_offset: 'int | ir.Value | None'=None, static_byte_offset: 'int'=0, elem_type: 'ir.Type | None'=None, no_wrap_flags=None) -> 'ir.Value':
    """Build an LLVM GEP from a base pointer plus byte offsets."""
    _gep_dynamic_index_sentinel = -2 ** 31
    base_ptr = _unwrap_value(base_ptr)
    if not isinstance(static_byte_offset, int):
        raise TypeError(f'static_byte_offset must be int, got {type(static_byte_offset).__name__}')
    if elem_type is None:
        elem_type = _buffer_ops__T.i8()
    elif callable(elem_type):
        elem_type = elem_type()
    if byte_offset is None:
        dynamic_indices = []
        raw_constant_indices = [int(static_byte_offset)]
    elif isinstance(byte_offset, int):
        dynamic_indices = []
        raw_constant_indices = [int(byte_offset) + int(static_byte_offset)]
    else:
        offset_val = _unwrap_value(byte_offset)
        if isinstance(offset_val.type, ir.IndexType):
            offset_val = fx.Int64(offset_val).ir_value()
        elif not isinstance(offset_val.type, ir.IntegerType):
            raise TypeError(f'byte_offset must be int, index, or integer-typed MLIR value; got {offset_val.type}')
        if static_byte_offset != 0:
            from flydsl._mlir.dialects import arith as std_arith
            static_type = offset_val.type
            static_attr = ir.IntegerAttr.get(static_type, int(static_byte_offset))
            static_const = _unwrap_value(std_arith.ConstantOp(static_type, static_attr).result)
            offset_val = _unwrap_value(std_arith.AddIOp(offset_val, static_const).result)
        dynamic_indices = [offset_val]
        raw_constant_indices = [_gep_dynamic_index_sentinel]
    return llvm.GEPOp(base_ptr.type, base_ptr, dynamic_indices, raw_constant_indices, elem_type, no_wrap_flags).result

class BufferResourceDescriptor:
    """AMD Buffer Resource Descriptor

    A buffer resource descriptor contains:
    - base_pointer: Scalar base pointer (wave-uniform, stored in SGPRs)
    - stride: Stride for structured buffers (typically 0 for contiguous)
    - num_records: Buffer size in bytes
    - flags: Data format and access flags

    The descriptor is stored in a special LLVM pointer type (!llvm.ptr<8>)
    """

    def __init__(self, rsrc: 'ir.Value'):
        """Initialize with ROCDL resource descriptor value."""
        self.rsrc = rsrc

    @staticmethod
    @dsl_loc_tracing
    def from_memref(memref_val: 'ir.Value', stride: 'int'=0, max_size: 'bool'=True, data_format: 'str'='f32', num_records_bytes: 'int | ir.Value | None'=None, base_byte_offset: 'int | ir.Value | None'=None) -> 'BufferResourceDescriptor':
        """Create buffer resource descriptor from memref.

        Args:
            memref_val: Memref value to create descriptor for
            stride: Stride in elements (0 for contiguous)
            max_size: If True, use max buffer size for flexibility
            num_records_bytes: Override buffer size (in BYTES) used by hardware OOB checking.
                              If provided, this takes precedence over `max_size`.
            base_byte_offset: Optional byte offset added to the descriptor base pointer.
            data_format: Data format ('f32', 'f16', 'i32', etc.)

        Returns:
            BufferResourceDescriptor instance

        Example:
            >>> rsrc = BufferResourceDescriptor.from_memref(A)
        """
        raw_val = _unwrap_value(memref_val)
        from flydsl._mlir.dialects import fly as _fly
        ptr_type = ir.Type.parse('!llvm.ptr')
        base_ptr = _fly.extract_aligned_pointer_as_index(ptr_type, raw_val)
        if base_byte_offset is not None:
            base_ptr = get_element_ptr(base_ptr, byte_offset=base_byte_offset)
        flags_val = _get_buffer_flags()
        flags = fx.Int32(flags_val).ir_value()
        stride_val = fx.Int16(stride).ir_value()

        def _num_records_from_memref_type() -> 'int | None':
            """Best-effort: derive logical buffer size (in bytes) from static memref type."""
            try:
                mt = ir.MemRefType(_unwrap_value(memref_val).type)
                shape = list(mt.shape)
                if any((int(d) < 0 for d in shape)):
                    return None
                elem_t = mt.element_type
                elem_bits = getattr(elem_t, 'width', None)
                if elem_bits is None:
                    return None
                elem_bytes = int(elem_bits) // 8
                if elem_bytes <= 0:
                    return None
                num_elems = 1
                for d in shape:
                    num_elems *= int(d)
                return int(num_elems) * int(elem_bytes)
            except Exception:
                return None
        if num_records_bytes is not None:
            if isinstance(num_records_bytes, int):
                nbytes = int(num_records_bytes)
                nbytes = max(0, nbytes)
                nbytes = min(nbytes, 4294967295)
                num_records = fx.Int64(nbytes).ir_value()
            else:
                num_records = fx.Int64(_unwrap_value(num_records_bytes)).ir_value()
        elif max_size:
            num_records = fx.Int64(4294967295).ir_value()
        else:
            nbytes = _num_records_from_memref_type()
            if nbytes is None:
                num_records = fx.Int64(4294967295).ir_value()
            else:
                nbytes = min(nbytes, 4294967295)
                num_records = fx.Int64(int(nbytes)).ir_value()
        rsrc_type = ir.Type.parse('!llvm.ptr<8>')
        rsrc = fx.rocdl.make_buffer_rsrc(rsrc_type, base_ptr, stride_val, num_records, flags)
        return BufferResourceDescriptor(rsrc)

@dsl_loc_tracing
def create_buffer_resource_from_addr(addr_i64: 'ir.Value', *, num_records_bytes: 'int | ir.Value | None'=None) -> 'ir.Value':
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
    addr_i64 = _unwrap_value(addr_i64)
    ptr_type = fx.PointerType.get(_buffer_ops__T.i8(), fx.AddressSpace.Generic, 1)
    base_ptr = fx.to_llvm_ptr(fx.inttoptr(ptr_type, addr_i64))
    flags = fx.Int32(_get_buffer_flags()).ir_value()
    stride = fx.Int16(0).ir_value()
    if num_records_bytes is None:
        num_records = fx.Int64(4294967295).ir_value()
    elif isinstance(num_records_bytes, int):
        nbytes = max(0, min(int(num_records_bytes), 4294967295))
        num_records = fx.Int64(nbytes).ir_value()
    else:
        num_records = fx.Int64(_unwrap_value(num_records_bytes)).ir_value()
    rsrc_type = ir.Type.parse('!llvm.ptr<8>')
    return fx.rocdl.make_buffer_rsrc(rsrc_type, base_ptr, stride, num_records, flags)

@dsl_loc_tracing
def create_buffer_resource(memref_val: 'ir.Value', stride: 'int'=0, max_size: 'bool'=True, *, num_records_bytes: 'int | ir.Value | None'=None, base_byte_offset: 'int | ir.Value | None'=None) -> 'ir.Value':
    """Create AMD buffer resource descriptor from memref.

    This is a simplified wrapper around BufferResourceDescriptor.from_memref()
    that returns the raw ROCDL resource value.

    Args:
        memref_val: Memref value
        stride: Buffer stride (0 for contiguous)
        max_size: Use maximum buffer size
        num_records_bytes: Override buffer size in bytes.
        base_byte_offset: Optional byte offset added to the descriptor base pointer.

    Returns:
        ROCDL buffer resource descriptor (!llvm.ptr<8>)

    Example:
        >>> rsrc = create_buffer_resource(A)
        >>> data = buffer_load(rsrc, offset)
    """
    desc = BufferResourceDescriptor.from_memref(memref_val, stride, max_size, num_records_bytes=num_records_bytes, base_byte_offset=base_byte_offset)
    return desc.rsrc

@dsl_loc_tracing
def buffer_load(rsrc: 'ir.Value', offset: 'ir.Value', vec_width: 'int'=4, dtype=None, mask: 'ir.Value | None'=None, cache_modifier: 'int'=0, soffset_bytes: 'int | ir.Value | None'=None, is_scalar: 'bool'=False) -> 'ir.Value':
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
                      SMEM cache and land the result directly in SGPRs. Restricted to vec_width 1, 4, 8 or 16;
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
        if vec_width not in (1, 4, 8, 16):
            raise ValueError(f'buffer_load(is_scalar=True): unsupported vec_width={vec_width}')
        if mask is not None or soffset_bytes is not None:
            raise ValueError('buffer_load(is_scalar=True) does not support mask or soffset_bytes')
        dtype = _buffer_ops__T.i32()
    elif dtype is None:
        dtype = _buffer_ops__T.f32()
    elif hasattr(dtype, 'ir_type'):
        dtype = dtype.ir_type
    offset = fx.Int32(_unwrap_value(offset))
    element_bytes = dtype.width // 8
    offset = offset * element_bytes
    if mask is not None:
        offset = fx.Boolean(_unwrap_value(mask)).select(offset, 2147483647)
    if vec_width == 1:
        result_type = dtype
    else:
        result_type = ir.VectorType.get([vec_width], dtype)
    if is_scalar:
        rsrc_v4 = _ptr8_to_v4i32(rsrc)
        cache_policy = fx.Int32(cache_modifier).ir_value()
        suffix = 'i32' if vec_width == 1 else f'v{vec_width}i32'
        return llvm.call_intrinsic(result_type, f'llvm.amdgcn.s.buffer.load.{suffix}', [rsrc_v4, offset.ir_value(), cache_policy], [], [])
    soffset = fx.Int32(0 if soffset_bytes is None else _unwrap_value(soffset_bytes)).ir_value()
    aux = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), cache_modifier) if _RAW_PTR_BUFFER_AUX_IS_ATTRIBUTE else fx.Int32(cache_modifier).ir_value()
    return fx.rocdl.raw_ptr_buffer_load(result_type, rsrc, offset.ir_value(), soffset, aux=aux)

@dsl_loc_tracing
def buffer_store(data: 'ir.Value', rsrc: 'ir.Value', offset: 'ir.Value', mask: 'ir.Value | None'=None, cache_modifier: 'int'=0, *, soffset_bytes: 'int | ir.Value | None'=None, offset_is_bytes: 'bool'=False):
    """AMD buffer store operation.

    Store data to global memory using buffer descriptor and offset.

    Args:
        data: Data to store (scalar or vector)
        rsrc: Buffer resource descriptor (!llvm.ptr<8>)
        offset: Offset in elements (i32 type)
        mask: Optional mask for predicated store (i1 type)
        cache_modifier: Cache control flags (0 for default)

    Example:
        >>> buffer_store(data, rsrc, offset)
        >>>
        >>> # Store with mask
        >>> buffer_store(data, rsrc, offset, mask=valid)
    """
    data = _unwrap_value(data)
    rsrc = _unwrap_value(rsrc)
    offset = fx.Int32(_unwrap_value(offset))
    if not offset_is_bytes:
        data_type = data.type
        if hasattr(data_type, 'element_type'):
            element_type = data_type.element_type
        else:
            element_type = data_type
        element_bytes = element_type.width // 8
        offset = offset * element_bytes
    if mask is not None:
        offset = fx.Boolean(_unwrap_value(mask)).select(offset, 2147483647)
    soffset = fx.Int32(0 if soffset_bytes is None else _unwrap_value(soffset_bytes)).ir_value()
    aux = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), cache_modifier) if _RAW_PTR_BUFFER_AUX_IS_ATTRIBUTE else fx.Int32(cache_modifier).ir_value()
    fx.rocdl.raw_ptr_buffer_store(data, rsrc, offset.ir_value(), soffset, aux=aux)
_ns_buffer_ops = _types_mod.SimpleNamespace(BufferResourceDescriptor=BufferResourceDescriptor, _RAW_PTR_BUFFER_AUX_IS_ATTRIBUTE=_RAW_PTR_BUFFER_AUX_IS_ATTRIBUTE, _buffer_ops__T=_buffer_ops__T, _get_buffer_flags=_get_buffer_flags, _ptr8_to_v4i32=_ptr8_to_v4i32, _unwrap_value=_unwrap_value, buffer_load=buffer_load, buffer_store=buffer_store, create_buffer_resource=create_buffer_resource, create_buffer_resource_from_addr=create_buffer_resource_from_addr, dsl_loc_tracing=dsl_loc_tracing, fx=fx, get_element_ptr=get_element_ptr, inspect=inspect, ir=ir, is_rdna_arch=is_rdna_arch, llvm=llvm)

# ---- inlined: tensor_shim ----
import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl.expr import ptrtoint, range_constexpr
from flydsl.utils import env

def ptr_rsrc(ptr, num_records_bytes=None):
    """Convert an fx.Pointer kernel arg to a buffer resource for buffer_load/store.

    ``num_records_bytes`` may be a runtime value, for a hardware OOB check that
    zero-fills rather than reading stale bytes.
    """
    buffer_ops = _ns_buffer_ops
    return buffer_ops.create_buffer_resource_from_addr(fx.Int64(ptrtoint(ptr)), num_records_bytes=num_records_bytes)

def ptr_arg(t: torch.Tensor, dtype=None):
    """Wrap a torch.Tensor as an fx.Pointer (PointerJitArg) for kernel launch."""
    if dtype is None:
        dtype = fx.Uint8
    type_name = type(t).__name__
    module_name = type(t).__module__
    if type_name == 'FakeTensor' or 'fake_tensor' in module_name:
        return flyc.from_c_void_p(dtype, 0)
    return flyc.from_c_void_p(dtype, t.data_ptr())

def _compile_and_run(exe, *args):
    """``flyc.compile(exe, *args)``: compiles **and** executes the kernel, and
    returns its ``CompiledFunction`` (None under compile-only)."""
    try:
        return flyc.compile(exe, *args)
    except Exception:
        try:
            while ir.Context.current is not None:
                ir.Context.current.__exit__(None, None, None)
        except Exception:
            pass
        raise

def _run_compiled(exe, *args, specialization_key=None):
    """First call: ``flyc.compile(exe, *args)`` compiles **and** executes the kernel.
    Subsequent calls: fast dispatch via the cached ``CompiledFunction``.

    A specialization key gives a multi-constexpr JitFunction one compiled
    callable per configuration. Factory-style launchers should leave it unset.
    """
    if env.compile.compile_only:
        _compile_and_run(exe, *args)
        return
    if specialization_key is None:
        cf = getattr(exe, '_cf', None)
    else:
        cache = getattr(exe, '_cf_by_specialization', None)
        cf = cache.get(specialization_key) if cache is not None else None
    if cf is not None:
        cf(*args)
        return
    cf = _compile_and_run(exe, *args)
    if specialization_key is None:
        exe._cf = cf
    else:
        if not hasattr(exe, '_cf_by_specialization'):
            exe._cf_by_specialization = {}
        exe._cf_by_specialization[specialization_key] = cf

def _to_raw(v):
    """Convert ArithValue / Numeric (Int32, Boolean, …) to raw ir.Value."""
    if isinstance(v, ir.Value):
        return v
    if hasattr(v, 'ir_value'):
        return _to_raw(v.ir_value())
    return ir.Value._CAPICreate(v._CAPIPtr)
_TORCH_TO_FX_DTYPE = {torch.float64: fx.Float64, torch.float32: fx.Float32, torch.float16: fx.Float16, torch.bfloat16: fx.BFloat16, torch.bool: fx.Boolean, torch.int8: fx.Int8, torch.uint8: fx.Uint8, torch.int16: fx.Int16, torch.int32: fx.Int32, torch.int64: fx.Int64}
for _torch_name, _fx_name in (('float8_e4m3fn', 'Float8E4M3FN'), ('float8_e4m3fnuz', 'Float8E4M3FNUZ'), ('float8_e5m2', 'Float8E5M2'), ('float8_e5m2fnuz', 'Float8E5M2FNUZ'), ('float8_e8m0fnu', 'Float8E8M0FNU'), ('float4_e2m1fn_x2', 'Float4E2M1FNx2')):
    if hasattr(torch, _torch_name) and hasattr(fx, _fx_name):
        _TORCH_TO_FX_DTYPE[getattr(torch, _torch_name)] = getattr(fx, _fx_name)
del _torch_name, _fx_name

# ---- inlined: act ----
from typing import NamedTuple
import flydsl.expr as fx
from flydsl.expr import const_expr, rocdl
from flydsl.expr.typing import T as _act__T

def sigmoid_batch(xs, *, alpha=1.0):
    """Emit all exponentials before their reciprocals to preserve batch scheduling."""
    e = [fx.exp2(x * fx.Float32(-alpha * LOG2E), fastmath='afn') for x in xs]
    return [fx.Float32(rocdl.rcp(_act__T.f32, _to_raw(fx.Float32(1.0) + ei))) for ei in e]

def sigmoid_f32(g, *, alpha=1.0):
    return sigmoid_batch([g], alpha=alpha)[0]

def clamp_gate_up(g, u, neg_limit):
    """Upper-bound the gate and symmetrically clamp the up value."""
    return (-fx.max(-g, neg_limit), fx.max(-fx.max(-u, neg_limit), neg_limit))

def silu_mul_batch(gs, us):
    sig = sigmoid_batch(gs)
    return [gs[i] * sig[i] * us[i] for i in range(len(gs))]

def silu_clamped_mul_batch(gates, ups, neg_clamp_limit):
    """Clamped SiLU with unit sigmoid slope and no offset on the up branch."""
    clamped = [clamp_gate_up(gate, up, neg_clamp_limit) for gate, up in zip(gates, ups)]
    return silu_mul_batch([gate for gate, _ in clamped], [up for _, up in clamped])

def swiglu_mul_batch(gs, us, neg_clamp_limit):
    out = []
    for i in range(len(gs)):
        gate, up = clamp_gate_up(gs[i], us[i], neg_clamp_limit)
        out.append(gate * sigmoid_f32(fx.Float32(1.702) * gate) * (up + fx.Float32(1.0)))
    return out

def tanh_batch(xs):
    """Sign-restored tanh with exp2 and reciprocal operations grouped by stage."""
    neg_two_log2e = fx.Float32(-2.0 * LOG2E)
    es = []
    for x in xs:
        abs_x = fx.max(x, -x)
        es.append(fx.exp2(abs_x * neg_two_log2e, fastmath='afn'))
    recips = [fx.Float32(rocdl.rcp(_act__T.f32, _to_raw(fx.Float32(1.0) + e))) for e in es]
    zero = fx.Float32(0.0)
    out = []
    for i, x in enumerate(xs):
        tanh_abs = (fx.Float32(1.0) - es[i]) * recips[i]
        out.append((x > zero).select(tanh_abs, -tanh_abs))
    return out

def tanh_f32(x):
    return tanh_batch([x])[0]

def situ_mul(g, u, beta, beta_rcp, lbeta, lbeta_rcp, *, tanh=tanh_f32):
    gate = beta * tanh(g * beta_rcp) * sigmoid_f32(g)
    up = lbeta * tanh(u * lbeta_rcp)
    return gate * up

def situ_mul_batch(gs, us, beta, beta_rcp, lbeta, lbeta_rcp, neg_clamp_limit):
    """SiTUv2 activation (aiter mixed_moe situ_mul_vec4):
        situ(g)    = beta * tanh(g / beta) * sigmoid(g)
        situ_up(u) = linear_beta * tanh(u / linear_beta)
        out        = situ(clamp_gate(g)) * situ_up(clamp_lin(u))
    clamp_gate: g <= +limit (upper only); clamp_lin: u in [-limit, +limit].

    beta/beta_rcp/lbeta/lbeta_rcp and neg_clamp_limit are runtime fx.Float32
    scalars (nothing baked; one kernel serves any beta/limit). neg_clamp_limit is
    -swiglu_limit (host-negated), so the clamp matches the a8w4/mixed_moe situv2
    path exactly: a +inf limit -> -inf -> maximumf no-op = no clamp; a finite
    limit clamps. Do NOT drop the clamp -- at large linear_beta the model expects
    the clamp and no-clamp diverges badly (a16w4 must match a8w4).
    """
    out = []
    for i in range(len(gs)):
        g, u = clamp_gate_up(gs[i], us[i], neg_clamp_limit)
        out.append(situ_mul(g, u, beta, beta_rcp, lbeta, lbeta_rcp))
    return out

class SituParams(NamedTuple):
    """Runtime SiTUv2 scalars, as :func:`situ_mul_batch` wants them.

    Built by :func:`situ_params` so the ``-swiglu_limit`` negation happens once, next
    to the reason for it, instead of inside every caller's epilogue loop.
    """
    beta: object
    beta_rcp: object
    linear_beta: object
    linear_beta_rcp: object
    neg_clamp_limit: object

def gate_up_act(act, gs, us, situ=None):
    """Fused gate+up epilogue activation: ``act(gate) * up``.

    ``act`` is "silu", "silu_clamped", "swiglu", or "situv2";
    ``situ`` carries runtime parameters for every mode except plain "silu".
    """
    if const_expr(act == 'silu_clamped'):
        return silu_clamped_mul_batch(gs, us, situ.neg_clamp_limit)
    if const_expr(act == 'situv2'):
        return situ_mul_batch(gs, us, *situ)
    if const_expr(act == 'swiglu'):
        return swiglu_mul_batch(gs, us, situ.neg_clamp_limit)
    return silu_mul_batch(gs, us)

# ---- inlined: layout_utils ----
import builtins as _builtins
import re
import flydsl.expr as fx
from flydsl._mlir import ir

def _is_pow2(n):
    """Return True when *n* is a positive power of two."""
    return n > 0 and n & n - 1 == 0

def _div_pow2(val, divisor):
    """Unsigned divide index *val* by a **compile-time** power-of-2 *divisor*.

    Emits ``arith.shrui`` (1 VALU cycle) instead of ``arith.divui``
    (10-15 VALU cycles on CDNA).
    """
    assert _is_pow2(divisor), f'{divisor} is not a power of 2'
    return fx.Index(val) >> divisor.bit_length() - 1

def _mod_pow2(val, modulus):
    """Unsigned remainder of index *val* by a **compile-time** power-of-2 *modulus*.

    Emits ``arith.andi`` (1 VALU cycle) instead of ``arith.remui``.
    """
    return fx.Index(val) & modulus - 1

def _parse_dim(tok):
    """Parse a single dimension token: '?' -> None, otherwise int."""
    tok = tok.strip()
    return None if tok == '?' else int(tok)

def _parse_layout(ly):
    """Parse '(s0,s1,...):(d0,d1,...)' -> (shapes, strides) as lists (None for '?')."""
    ly_str = str(ly.type) if hasattr(ly, 'type') else str(ly)
    m = re.search('\\(([^)]+)\\):\\(([^)]+)\\)', ly_str)
    if not m:
        return None
    shapes = [_parse_dim(s) for s in m.group(1).split(',')]
    strides = [_parse_dim(s) for s in m.group(2).split(',')]
    return (shapes, strides)

def _has_dynamic_strides(strides):
    """Check if any stride is dynamic (None)."""
    return any((s is None for s in strides))

def idx2crd(idx, layout):
    """Decompose flat index into a list of coordinate values.

    For static layouts, computes coordinates with plain arith ops.
    Power-of-2 strides/shapes use shift/mask instead of div/rem.
    For dynamic layouts, falls back to fx.idx2crd + fx.get.
    """
    parsed = _parse_layout(layout)
    if parsed is None or _has_dynamic_strides(parsed[1]):
        result = fx.idx2crd(fx.Int32(idx), layout)
        ndims = len(parsed[1]) if parsed else 1
        return [fx.get(result, i) for i in range(ndims)]
    idx = fx.Index(idx)
    shapes, strides = parsed
    ndims = len(strides)
    ordered = sorted([(i, s, sz) for i, s, sz in _builtins.zip(range(ndims), strides, shapes) if s != 0], key=lambda x: x[1], reverse=True)
    coords = [None] * ndims
    remaining = idx
    for i, stride_val, size_val in ordered:
        if stride_val == 1:
            c = remaining
        elif _is_pow2(stride_val):
            c = _div_pow2(remaining, stride_val)
        else:
            c = remaining // stride_val
        if size_val is not None:
            if _is_pow2(size_val):
                c = _mod_pow2(c, size_val)
            else:
                c = c % fx.Index(size_val)
        coords[i] = c
    for i in range(ndims):
        if coords[i] is None:
            coords[i] = remaining
    return coords

def _layout_utils__crd2idx(crd, layout):
    """Compute flat index from a coordinate tuple/list.

    For static layouts, computes with plain arith ops.
    For dynamic layouts, falls back to fx.crd2idx with fx.make_coord.
    """
    if not isinstance(crd, (list, tuple)):
        crd = [crd]
    parsed = _parse_layout(layout)
    if parsed is None or _has_dynamic_strides(parsed[1]):
        crd_i32 = [fx.Int32(c) if isinstance(c, fx.Index) or isinstance(getattr(c, 'type', None), ir.IndexType) else c for c in crd]
        return fx.Index(fx.get_scalar(fx.crd2idx(fx.make_coord(*crd_i32), layout)))
    _, strides = parsed
    result = None
    for coord_v, stride_v in _builtins.zip(crd, strides):
        if stride_v == 0:
            continue
        term = coord_v if stride_v == 1 else fx.Index(coord_v) * stride_v
        result = term if result is None else result + term
    return result if result is not None else fx.Index(0)

# ---- inlined: mfma_epilogues ----
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import T as _mfma_epilogues__T

def default_epilog(*, m_repeat: 'int', lane_div_16, bx_m, body_row: 'Callable'):
    """Iterate the standard MFMA 16x16 row mapping and call `body_row(...)`.

    The mapping matches the common MFMA fragment layout used across kernels in this repo.

    Args:
      m_repeat: tile_m // 16 (python int).
      lane_div_16: index Value (0..3).
      bx_m: base row (index Value). For MoE, this is the base sorted-row for the tile.
      body_row: callback invoked as:
        body_row(mi=<int>, ii=<int>, row_in_tile=<index>, row=<index>)
    """
    bx_m_v = bx_m
    lane_div_16_mul4 = lane_div_16 * 4
    ii_idx_list = [fx.Index(ii) for ii in range(4)]
    for mi in range_constexpr(m_repeat):
        mi_base = fx.Index(mi * 16).ir_value()
        for ii in range_constexpr(4):
            row_off = lane_div_16_mul4 + ii_idx_list[ii]
            row_in_tile = mi_base + row_off
            row = bx_m_v + row_in_tile
            body_row(mi=mi, ii=ii, row_in_tile=row_in_tile, row=row)

def c_shuffle_epilog(*, tile_m: 'int', tile_n: 'int', e_vec: 'int'=2, cshuffle_nlane: 'int'=32, block_size: 'int'=256, m_repeat: 'int', num_acc_n: 'int', tx, lane_div_16, lane_mod_16, bx_m, by_n, n_tile_base, lds_out, frag_elem_type: 'ir.Type | None'=None, write_row_to_lds: 'Callable', precompute_row: 'Callable | None'=None, store_pair: 'Callable', lds_out_split=None, lds_row_offset=None):
    """LDS CShuffle epilogue skeleton.

    Call pattern:
      - `write_row_to_lds(...)` is called once per MFMA row produced by this thread.
        It is responsible for writing all ni columns for that row into `lds_out`.
      - `store_pair(...)` is called for each (row_local, col_pair0) half2 after shuffle.

    `store_pair` can implement either global stores or atomics.
    """
    if int(block_size) <= 0 or int(block_size) % int(cshuffle_nlane) != 0:
        raise ValueError(f'block_size ({block_size}) must be divisible by cshuffle_nlane ({cshuffle_nlane})')
    cshuffle_mlane = int(block_size) // int(cshuffle_nlane)
    if int(tile_m) % cshuffle_mlane != 0:
        raise ValueError(f'tile_m must be divisible by CShuffleMLane ({cshuffle_mlane}), got tile_m={tile_m}')
    if int(e_vec) <= 0:
        raise ValueError(f'e_vec must be positive, got {e_vec}')
    if int(tile_n) % (int(cshuffle_nlane) * int(e_vec)) != 0:
        raise ValueError(f'tile_n must be divisible by (CShuffleNLane*EVec) = {cshuffle_nlane * e_vec}, got tile_n={tile_n}')
    if lds_out_split is not None:
        _half_n = int(tile_n) // 2
        _half_threads = int(block_size) // 2
        EVec = int(e_vec)
        CShuffleNLane_s = min(int(cshuffle_nlane), _half_n // EVec)
        if _half_threads % CShuffleNLane_s != 0:
            raise ValueError(f'half_threads={_half_threads} not divisible by CShuffleNLane_split={CShuffleNLane_s}')
        CShuffleMLane_s = _half_threads // CShuffleNLane_s
        if int(tile_m) % CShuffleMLane_s != 0:
            raise ValueError(f'tile_m={tile_m} not divisible by CShuffleMLane_split={CShuffleMLane_s}')
        m_reps_s = int(tile_m) // CShuffleMLane_s
        n_reps_s = _half_n // (CShuffleNLane_s * EVec)
        _half_n_idx = fx.Index(_half_n).ir_value()
        _half_thr_idx = fx.Index(_half_threads).ir_value()
        _zero_idx = fx.Index(0).ir_value()
        _is_group_b = fx.Index(tx) >= fx.Index(_half_thr_idx)
        n_tile_base_v = n_tile_base
        col_base_local_a = n_tile_base_v + lane_mod_16
        col_base_local_b = col_base_local_a - _half_n_idx

        def _write_row_split(mi: 'int', ii: 'int', row_in_tile, row):
            row_base_lds = row_in_tile * _half_n_idx

            @flyc.jit
            def _write_group():
                if _is_group_b:
                    write_row_to_lds(mi=mi, ii=ii, row_in_tile=row_in_tile, row=row, row_base_lds=row_base_lds, col_base_local=col_base_local_b, num_acc_n=num_acc_n, lds_out=lds_out_split)
                else:
                    write_row_to_lds(mi=mi, ii=ii, row_in_tile=row_in_tile, row=row, row_base_lds=row_base_lds, col_base_local=col_base_local_a, num_acc_n=num_acc_n, lds_out=lds_out)
            _write_group()
        gpu.barrier()
        default_epilog(m_repeat=m_repeat, lane_div_16=lane_div_16, bx_m=bx_m, body_row=_write_row_split)
        gpu.barrier()
        tx_local = tx - _is_group_b.select(_half_thr_idx, _zero_idx)
        c_nlane_s = fx.Index(CShuffleNLane_s).ir_value()
        m_lane_s = tx_local // c_nlane_s
        n_lane_s = tx_local % c_nlane_s
        c_evec = fx.Index(EVec).ir_value()
        if frag_elem_type is None:
            frag_elem_type = _mfma_epilogues__T.f16
        vec_frag = _mfma_epilogues__T.vec(EVec, frag_elem_type)
        bx_m_v = bx_m
        by_n_v = by_n
        _precomputed_rows_s = []
        for mr in range_constexpr(m_reps_s):
            row_base_m = fx.Index(mr * CShuffleMLane_s).ir_value()
            row_local = row_base_m + m_lane_s
            row = bx_m_v + row_local
            row_ctx_raw = precompute_row(row_local=row_local, row=row) if precompute_row is not None else None
            row_ctx = row_ctx_raw
            row_pred = None
            if isinstance(row_ctx_raw, tuple) and len(row_ctx_raw) == 2:
                row_ctx, row_pred = row_ctx_raw
            _precomputed_rows_s.append((row_local, row, row_ctx, row_pred))
        for mr in range_constexpr(m_reps_s):
            row_local, row, row_ctx, row_pred = _precomputed_rows_s[mr]

            def _do_store_row_split(row=row, row_ctx=row_ctx, row_local=row_local):
                row_base_lds = row_local * _half_n_idx
                for nr in range_constexpr(n_reps_s):
                    col_base_nr = fx.Index(nr * (CShuffleNLane_s * EVec)).ir_value()
                    col_pair0_local = col_base_nr + n_lane_s * c_evec
                    lds_idx = row_base_lds + col_pair0_local

                    @flyc.jit
                    def _grp_load_store(lds_idx=lds_idx, col_pair0_local=col_pair0_local, row=row, row_ctx=row_ctx, row_local=row_local):
                        if _is_group_b:
                            frag = fx.ptr_load(lds_out_split + fx.Int32(lds_idx), result_type=vec_frag).ir_value()
                            col_pair0 = col_pair0_local + _half_n_idx
                        else:
                            frag = fx.ptr_load(lds_out + fx.Int32(lds_idx), result_type=vec_frag).ir_value()
                            col_pair0 = col_pair0_local + _zero_idx
                        store_pair(row_local=row_local, row=row, row_ctx=row_ctx, col_pair0=col_pair0, col_g0=by_n_v + col_pair0, frag=frag)
                    _grp_load_store()
            if row_pred is not None:

                @flyc.jit
                def _row_guard_split():
                    if row_pred:
                        _do_store_row_split()
                _row_guard_split()
            else:
                _do_store_row_split()
        return
    tile_n_idx = fx.Index(int(tile_n)).ir_value()
    n_tile_base_v = n_tile_base
    col_base_local = n_tile_base_v + lane_mod_16
    _lds_row_base_offset = lds_row_offset * tile_n_idx if lds_row_offset is not None else None

    def _write_row(mi: 'int', ii: 'int', row_in_tile, row):
        row_base_lds = row_in_tile * tile_n_idx
        if _lds_row_base_offset is not None:
            row_base_lds = row_base_lds + _lds_row_base_offset
        write_row_to_lds(mi=mi, ii=ii, row_in_tile=row_in_tile, row=row, row_base_lds=row_base_lds, col_base_local=col_base_local, num_acc_n=num_acc_n, lds_out=lds_out)
    gpu.barrier()
    default_epilog(m_repeat=m_repeat, lane_div_16=lane_div_16, bx_m=bx_m, body_row=_write_row)
    gpu.barrier()
    CShuffleNLane = int(cshuffle_nlane)
    CShuffleMLane = int(cshuffle_mlane)
    EVec = int(e_vec)
    m_reps_shuffle = int(tile_m) // CShuffleMLane
    n_reps_shuffle = int(tile_n) // (CShuffleNLane * EVec)
    c_nlane = fx.Index(CShuffleNLane)
    m_lane = tx // c_nlane
    n_lane = tx % c_nlane
    c_evec = fx.Index(EVec)
    if frag_elem_type is None:
        frag_elem_type = _mfma_epilogues__T.f16
    vec_frag = _mfma_epilogues__T.vec(EVec, frag_elem_type)
    bx_m_v = bx_m
    by_n_v = by_n
    _precomputed_rows = []
    for mr in range_constexpr(m_reps_shuffle):
        row_base_m = fx.Index(mr * CShuffleMLane).ir_value()
        row_local = row_base_m + m_lane
        row = bx_m_v + row_local
        row_ctx_raw = precompute_row(row_local=row_local, row=row) if precompute_row is not None else None
        row_ctx = row_ctx_raw
        row_pred = None
        if isinstance(row_ctx_raw, tuple) and len(row_ctx_raw) == 2:
            row_ctx, row_pred = row_ctx_raw
        _precomputed_rows.append((row_local, row, row_ctx, row_pred))
    for mr in range_constexpr(m_reps_shuffle):
        row_local, row, row_ctx, row_pred = _precomputed_rows[mr]

        def _do_store_row(row=row, row_ctx=row_ctx, row_local=row_local):
            row_base_lds = row_local * tile_n_idx
            if _lds_row_base_offset is not None:
                row_base_lds = row_base_lds + _lds_row_base_offset
            for nr in range_constexpr(n_reps_shuffle):
                col_base_nr = fx.Index(nr * (CShuffleNLane * EVec)).ir_value()
                col_pair0 = col_base_nr + n_lane * c_evec
                lds_idx_pair = row_base_lds + col_pair0
                frag = fx.ptr_load(lds_out + fx.Int32(lds_idx_pair), result_type=vec_frag).ir_value()
                store_pair(row_local=row_local, row=row, row_ctx=row_ctx, col_pair0=col_pair0, col_g0=by_n_v + col_pair0, frag=frag)
        if row_pred is not None:

            @flyc.jit
            def _row_guard():
                if row_pred:
                    _do_store_row()
            _row_guard()
        else:
            _do_store_row()

# ---- inlined: mfma_preshuffle_pipeline ----
from dataclasses import dataclass
import flydsl.expr as fx
from flydsl.expr.typing import T as _mfma_preshuffle_pipeline__T

def _mfma_preshuffle_pipeline__crd2idx(crd, layout):
    """crd2idx returning an index-typed value (unwraps fly.int_tuple)."""
    return fx.Index(fx.get_scalar(fx.crd2idx(crd, layout))).ir_value()

def swizzle_xor16(row, col, k_blocks16):
    """XOR-with-row swizzle on the K dimension at 16B granularity.

    Computes: col XOR ((row & (k_blocks16 - 1)) * 16)

    k_blocks16 is always a power of 2 (tile_k_bytes / 16), so use
    bitwise AND instead of remui to save ~10 VALU cycles on CDNA.
    """
    rem = fx.Index(row) & k_blocks16 - 1
    return fx.Index(col) ^ rem * 16

def _buffer_load_vec(buffer_ops, rsrc, idx, *, elem_type, vec_elems, elem_bytes, offset_in_bytes, cache_modifier=0):
    """Load vec_elems elements via buffer_load dwordx[1,2,4] + bitcast."""
    elem_size = int(elem_bytes)
    load_bytes = int(vec_elems) * elem_size
    vec_width = load_bytes // 4
    if offset_in_bytes:
        idx_i32 = fx.Index(idx) >> 2
    elif elem_bytes == 2:
        idx_i32 = fx.Index(idx) >> 1
    else:
        idx_i32 = idx
    i32_val = buffer_ops.buffer_load(rsrc, idx_i32, vec_width=vec_width, dtype=_mfma_preshuffle_pipeline__T.i32, cache_modifier=cache_modifier)
    if vec_width == 1:
        i32_vec = fx.Vector.from_elements([i32_val], fx.Numeric.from_ir_type(_mfma_preshuffle_pipeline__T.i32))
    else:
        i32_vec = i32_val
    return fx.Vector(i32_vec).bitcast(fx.Numeric.from_ir_type(elem_type))

@dataclass(frozen=True)
class PreshuffleScaleLayout:
    """Container returned by `make_preshuffle_scale_layout`.

    The scale layout is ``(c_mn1, c_k1, 4, 16) : (stride_n0, stride_k0, stride_klane, 1)``.
    Callers compute flat index directly with plain arith::

        idx = mni * stride_n0 + ku * stride_k0 + k_lane * stride_klane + n_lane
    """
    layout_scale: 'object'
    stride_n0: 'object'
    stride_k0: 'object'
    stride_klane: 'object'

def make_preshuffle_scale_layout(*, c_mn, c_k, mn_pack: 'int'=2, k_pack: 'int'=2, elem_bytes: 'int'=4, scale_block_size: 'int'=32) -> 'PreshuffleScaleLayout':
    """Build scale layout matching aiter/CK preshuffle for FP4/FP8 microscale.

    Layout shape: ``(c_mn1, c_k1, 4, 16)`` where
    ``c_mn1 = c_mn / 16 / mn_pack`` and ``c_k1 = (c_k / scale_block_size) / 4 / k_pack``.
    """
    c16 = 16
    c4 = 4
    c_k_scale = c_k // scale_block_size
    c_mn1 = c_mn // c16 // mn_pack
    c_k1 = c_k_scale // c4 // k_pack
    if elem_bytes != mn_pack * k_pack:
        raise ValueError(f'elem_bytes of scale must be {mn_pack} * {k_pack}, got {elem_bytes!r}')
    stride_klane = c16
    stride_k0 = c4 * stride_klane
    stride_n0 = c_k1 * stride_k0
    c_mn1_i32 = fx.Int32(c_mn1)
    c_k1_i32 = fx.Int32(c_k1)
    stride_n0_i32 = fx.Int32(stride_n0)
    stride_k0_i32 = fx.Int32(stride_k0)
    stride_klane_i32 = fx.Int32(stride_klane)
    layout_scale = fx.make_layout((c_mn1_i32, c_k1_i32, 4, 16), stride=(stride_n0_i32, stride_k0_i32, stride_klane_i32, 1))
    return PreshuffleScaleLayout(layout_scale=layout_scale, stride_n0=stride_n0, stride_k0=stride_k0, stride_klane=stride_klane)

@dataclass(frozen=True)
class PreshuffleBLayout:
    """Container returned by `make_preshuffle_b_layout`."""
    layout_b: 'object'
    kpack_bytes: 'int'

def make_preshuffle_b_layout(*, c_n, c_k, kpack_bytes: 'int'=16, elem_bytes: 'int'=1, k_major: 'bool'=False) -> 'PreshuffleBLayout':
    """Build B layout matching aiter/CK preshuffle for A8 MFMA kernels.

    When *k_major* is True the block-level order is K-major (``k_blk`` outermost),
    matching the ``(0,3,1,4,2,5)`` shuffle permutation.  The default N-major
    order (``k_major=False``) matches the legacy ``(0,1,3,4,2,5)`` permutation.
    """
    if kpack_bytes not in (8, 16):
        raise ValueError(f'kpack_bytes must be 8 or 16, got {kpack_bytes!r}')
    c16 = 16
    c_kpack = kpack_bytes
    if elem_bytes not in (1, 2):
        raise ValueError(f'elem_bytes must be 1 or 2, got {elem_bytes!r}')
    c_k_bytes = c_k * elem_bytes
    n0 = c_n // c16
    c_kpack_elems = c_kpack if elem_bytes == 1 else c_kpack // elem_bytes
    stride_nlane = c_kpack_elems
    if k_major:
        c32 = 32
        c2 = 2
        c_k0 = c_k_bytes // c32
        klane_dim = 2
        stride_klane = c16 * stride_nlane
        stride_n0 = c2 * stride_klane
        stride_k0 = n0 * stride_n0
    else:
        c64 = 64
        c4 = 4
        c_k0 = c_k_bytes // c64
        klane_dim = 4
        stride_klane = c16 * stride_nlane
        stride_k0 = c4 * stride_klane
        stride_n0 = c_k0 * stride_k0
    kpack_elems_static = kpack_bytes if elem_bytes == 1 else kpack_bytes // elem_bytes
    n0_i32 = fx.Int32(n0)
    c_k0_i32 = fx.Int32(c_k0)
    stride_n0_i32 = fx.Int32(stride_n0)
    stride_k0_i32 = fx.Int32(stride_k0)
    stride_klane_i32 = fx.Int32(stride_klane)
    stride_nlane_i32 = fx.Int32(stride_nlane)
    stride_b = (stride_n0_i32, stride_k0_i32, stride_klane_i32, stride_nlane_i32, 1)
    layout_b = fx.make_layout((n0_i32, c_k0_i32, klane_dim, 16, kpack_elems_static), stride_b)
    return PreshuffleBLayout(layout_b=layout_b, kpack_bytes=kpack_bytes)

def tile_chunk_coord_i32(*, tx_i32_base, i: 'int', total_threads: 'int', layout_tile_div4, chunk_i32: 'int'=4):
    """Map (thread, chunk_id) -> (row_local, col_local_i32) for X/A loads."""
    if chunk_i32 not in (1, 2, 4):
        raise ValueError(f'chunk_i32 must be one of (1,2,4), got {chunk_i32!r}')
    chunk_off_i32 = i * total_threads * chunk_i32
    tile_idx_i32 = tx_i32_base + chunk_off_i32
    coord_local = fx.idx2crd(fx.Int32(tile_idx_i32), layout_tile_div4)
    row_local = fx.get(coord_local, 0)
    col_local_i32 = fx.get(coord_local, 1)
    return (row_local, col_local_i32)

def buffer_copy_gmem16_dwordx4(buffer_ops, *, elem_type, idx_i32, rsrc, vec_elems: 'int'=16, elem_bytes: 'int'=1):
    """Copy 16 bytes from global memory into regs via buffer-load dwordx4 lowering."""
    if int(vec_elems) <= 0:
        raise ValueError(f'vec_elems must be > 0, got {vec_elems!r}')
    return _buffer_load_vec(buffer_ops, rsrc, idx_i32, elem_type=elem_type, vec_elems=vec_elems, elem_bytes=elem_bytes, offset_in_bytes=False)

def _lds_store_xor16(*, lds_ptr, layout_lds, row_local, col_local_i32, tx_c4, k_blocks16, lds_base, vec_part, elem_bytes: 'int'):
    """Store one chunk into LDS (fly u8 ptr) with CK-style XOR16 K swizzle."""
    if elem_bytes not in (1, 2):
        raise ValueError(f'elem_bytes must be 1 or 2, got {elem_bytes!r}')
    col_swz_bytes = swizzle_xor16(row_local, col_local_i32 * tx_c4, k_blocks16)
    col_swz = col_swz_bytes if elem_bytes == 1 else col_swz_bytes // 2
    idx0 = _mfma_preshuffle_pipeline__crd2idx((fx.Int32(row_local), fx.Int32(col_swz)), layout_lds) + lds_base
    byte_off = fx.Int64(idx0) if elem_bytes == 1 else fx.Int64(idx0) * elem_bytes
    u8_ptr = fx.recast_iter(fx.Uint8, lds_ptr)
    fx.ptr_store(fx.Vector(vec_part).bitcast(fx.Uint8), u8_ptr + byte_off)

def lds_store_16b_xor16(*, lds_ptr, layout_lds, row_local, col_local_i32, tx_c4, k_blocks16, lds_base, vec_part_i32x4, elem_bytes: 'int'=1):
    """Store one 16B chunk into LDS (fly u8 ptr) with CK-style XOR16 K swizzle."""
    _lds_store_xor16(lds_ptr=lds_ptr, layout_lds=layout_lds, row_local=row_local, col_local_i32=col_local_i32, tx_c4=tx_c4, k_blocks16=k_blocks16, lds_base=lds_base, vec_part=vec_part_i32x4, elem_bytes=elem_bytes)

# ---- inlined: dpp_utils ----
import flydsl.expr as fx

def update_dpp_i32(old, src, dpp_ctrl: int, row_mask: int=15, bank_mask: int=15, bound_ctrl: bool=False, **kw):
    """Wrapper for ``llvm.amdgcn.update.dpp.i32``.

    DPP controls are immediate operands. Common CDNA values:
    280/264 for row xor-8, 276/260 for row xor-4, 78 for xor-2,
    and 177 for xor-1 within a 16-lane row.
    """
    return fx.rocdl.update_dpp(fx.Int32.ir_type, fx.Int32(old).ir_value(), fx.Int32(src).ir_value(), dpp_ctrl, row_mask, bank_mask, bound_ctrl, **kw)

def dpp_xor_f32(src, offset: int, **kw):
    """Return ``src`` from the lane selected by a 16-lane XOR DPP pattern."""
    from flydsl.expr.typing import T
    src_i32 = fx.Float32(src).bitcast(fx.Int32)
    if offset == 8:
        out_i32 = update_dpp_i32(src_i32, src_i32, 280, 15, 12, False, **kw)
        out_i32 = update_dpp_i32(out_i32, src_i32, 264, 15, 3, False, **kw)
    elif offset == 4:
        out_i32 = update_dpp_i32(src_i32, src_i32, 276, 15, 10, False, **kw)
        out_i32 = update_dpp_i32(out_i32, src_i32, 260, 15, 5, False, **kw)
    elif offset == 2:
        out_i32 = update_dpp_i32(src_i32, src_i32, 78, 15, 15, False, **kw)
    elif offset == 1:
        out_i32 = update_dpp_i32(src_i32, src_i32, 177, 15, 15, False, **kw)
    else:
        raise ValueError(f'dpp_xor_f32 only supports 16-lane offsets 1, 2, 4, 8; got {offset}')
    return out_i32.bitcast(T.f32)
_ns_dpp_utils = _types_mod.SimpleNamespace(dpp_xor_f32=dpp_xor_f32, fx=fx, update_dpp_i32=update_dpp_i32)

# ---- inlined: moe_common ----
from enum import Enum

class GateMode(str, Enum):
    """Gate/Up computation strategy for stage1 GEMM.

    SEPARATED:      Two separate B-tile streams (gate + up), default mode.
    MOCK_GATE_ONLY: Single B-tile stream over full [0, 2*inter_dim), simulates
                    gate-only by doubling grid X on top of SEPARATED layout.
                    Requires split-K (k_batch>1).  NOT true gate-only.
    GATE_ONLY:      Reserved for future true gate-only implementation.
    INTERLEAVE:     Weight rows interleave gate/up (gate[0], up[0], gate[1], ...).
                    pack_N=2 routes even/odd N subtiles.  NOT tied to split-K.
    """
    SEPARATED = 'separated'
    MOCK_GATE_ONLY = 'mock_gate_only'
    GATE_ONLY = 'gate_only'
    INTERLEAVE = 'interleave'

# ---- inlined: mx_types ----
class MxScaleRoundModeInt:
    """Bare-int mirror of C++ ``MxScaleRoundMode`` (mx_quant_utils.h).

    Values must stay 1:1 with the C++ enum and the pybind ``MxScaleRoundMode``
    class; the lazy loader below verifies this on first import of the
    pybind enum and raises :class:`AssertionError` on drift.
    """
    RoundDown = 0
    RoundUp = 1
    Even = 2
    Ceil = 3

class MxDtypeInt:
    """Bare-int mirror of C++ ``MxDtype`` (mx_quant_utils.h)."""
    FP4_E2M1 = 0
    FP8_E4M3 = 1
    FP8_E4M3_FNUZ = 2
MX_DEFAULT_ROUND_MODE = MxScaleRoundModeInt.RoundUp

# ---- inlined: chip_info ----


# ---- inlined: quant_utils ----
import flydsl.expr as fx
_DTYPE_CFG = {MxDtypeInt.FP4_E2M1: (2, 1042983595, 1), MxDtypeInt.FP8_E4M3: (8, 991054117, 3), MxDtypeInt.FP8_E4M3_FNUZ: (7, 998803593, 3)}

def emit_mx_e8m0_scale(local_max, *, mode: 'int'=MX_DEFAULT_ROUND_MODE, dtype: 'int'=MxDtypeInt.FP4_E2M1):
    """Emit IR computing the E8M0 block scale for an MX format.

    FlyDSL IR-builder analogue of PyTorch torchao ``to_mx(scaling_mode,
    elem_dtype)`` and the CPU torch ref
    :func:`aiter.utility.fp4_utils.f32_to_mx_e8m0_scale`. The four
    rounding formulas (FLOOR / RCEIL / CEIL / EVEN) are dtype-agnostic;
    ``dtype`` only selects ``target_max_pow2`` / ``max_pos`` / ``mbits``
    constants from :data:`_DTYPE_CFG`.

    See ``csrc/include/mx_quant_utils.h`` (``MxScaleRoundMode`` /
    ``MxDtype``) and :mod:`aiter.utility.mx_types` for the four formulas
    and cross-stack mapping (PyTorch torchao / NV / DSv4 / FlashInfer /
    AMD Quark naming).

    Args:
        local_max: f32 IR value, the (warp-reduced) ``max(|x|)`` of one
            block. Caller is responsible for the per-block reduction.
        mode: ``MxScaleRoundMode`` value -- accepts either the bare-int
            mirror :class:`aiter.utility.mx_types.MxScaleRoundModeInt`
            (recommended for FlyDSL kernel definitions) or the pybind11
            enum :class:`aiter.utility.mx_types.MxScaleRoundMode` (from
            user-facing code paths). Default ``RoundUp`` (industry
            consensus for MXFP4 and MXFP8).
        dtype: ``MxDtype`` value -- bare-int mirror or pybind11 enum.
            Default ``FP4_E2M1``.

    Returns:
        e8m0_biased: i32 IR value in the range ``[0, 0xFF]``. The caller
        derives ``quant_scale = (254 - e8m0_biased) << 23`` (bitcast to
        f32) for the multiplicative quant scale, and stores
        ``e8m0_biased`` as a ``uint8`` in the per-block scale tensor.
    """
    local_max = fx.Float32(local_max)
    mode_int = int(mode)
    dtype_int = int(dtype)
    if dtype_int not in _DTYPE_CFG:
        raise ValueError(f'emit_mx_e8m0_scale: unsupported dtype {dtype!r}; supported: {list(_DTYPE_CFG)}')
    target_max_pow2, max_pos_inv_bits, mbits = _DTYPE_CFG[dtype_int]

    def _clamp_u8(x):
        return fx.min(fx.max(x, 0), 255).ir_value()
    if mode_int == MxScaleRoundModeInt.RoundUp:
        inv_max_pos_f32 = fx.Int32(max_pos_inv_bits).bitcast(fx.Float32)
        working = local_max * inv_max_pos_f32
        working_i32 = working.bitcast(fx.Int32)
        mantissa = working_i32 & 8388607
        biased_exp = working_i32 >> 23 & 255
        mant_nonzero = mantissa != 0
        exp_field = mant_nonzero.select(biased_exp + 1, biased_exp)
        return _clamp_u8(exp_field)
    if mode_int == MxScaleRoundModeInt.RoundDown:
        amax_i32 = local_max.bitcast(fx.Int32)
        biased_exp = amax_i32 >> 23 & 255
        return _clamp_u8(biased_exp - target_max_pow2)
    if mode_int == MxScaleRoundModeInt.Ceil:
        amax_i32 = local_max.bitcast(fx.Int32)
        mantissa = amax_i32 & 8388607
        biased_exp = amax_i32 >> 23 & 255
        mant_nonzero = mantissa != 0
        biased_exp_bumped = mant_nonzero.select(biased_exp + 1, biased_exp)
        return _clamp_u8(biased_exp_bumped - target_max_pow2)
    if mode_int == MxScaleRoundModeInt.Even:
        val_to_add = 1 << 23 - mbits - 1
        amax_i32 = local_max.bitcast(fx.Int32)
        amax_rounded = amax_i32 + val_to_add & 4286578688
        biased_exp = amax_rounded >> 23 & 255
        return _clamp_u8(biased_exp - target_max_pow2)
    raise ValueError(f'emit_mx_e8m0_scale: unknown mode int {mode_int} for {mode!r} (expected one of MxScaleRoundModeInt: RoundDown={MxScaleRoundModeInt.RoundDown}, RoundUp={MxScaleRoundModeInt.RoundUp}, Even={MxScaleRoundModeInt.Even}, Ceil={MxScaleRoundModeInt.Ceil})')

def emit_f32_to_e2m1(qx_f32):
    """Convert a scaled f32 value to FP4 (E2M1) as a 4-bit unsigned nibble.

    Matches:
    - CPU Python ref ``aiter.utility.fp4_utils.f32_to_mxfp4`` (round-to-
      nearest-even normal/denormal/saturate paths)
    - HIP gfx950 HW builtin ``v_cvt_pk_fp4_*`` (exact RNE)
    - HIP gfx942 SW fallback ``even_round_e2m1`` (algorithmically equivalent
      RHA; can differ from the CPU ref by <=1 ULP at FP4 round thresholds
      due to GPU vs CPU fp32 computation order)

    Args:
        qx_f32: f32 IR value, the already-scaled value ``act * quant_scale``.

    Returns:
        e2m1: i32 IR value with the 4-bit nibble in the low bits (sign at
        bit 3, magnitude at bits 0-2). Pack two nibbles into a byte for
        FP4x2 storage.
    """
    denorm_bias = fx.Int32(1249902592)
    qx = fx.Float32(qx_f32).bitcast(fx.Int32)
    s = qx & 2147483648
    qx_abs = qx & 2147483647
    qx_abs_u = fx.Uint32(qx_abs)
    denormal_mask = qx_abs_u < 1065353216
    normal_mask = (qx_abs_u < 1086324736) & (qx_abs_u >= 1065353216)
    denorm_f32 = qx_abs.bitcast(fx.Float32) + denorm_bias.bitcast(fx.Float32)
    denormal_x = denorm_f32.bitcast(fx.Int32) - denorm_bias
    mant_odd = fx.Int32(qx_abs_u >> 22 & 1)
    normal_x = qx_abs + 3240099839 + mant_odd
    normal_x = fx.Uint32(normal_x) >> 22
    e2m1 = normal_mask.select(normal_x, 7)
    e2m1 = denormal_mask.select(denormal_x, e2m1)
    return (fx.Uint32(s) >> 28 | fx.Uint32(e2m1)).ir_value()

# ---- inlined: moe_sorting_kernel ----
import functools
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr
from flydsl.expr import rocdl as fly_rocdl
from flydsl.expr.typing import T as _moe_sorting_kernel__T
from flydsl.expr.typing import Vector as Vec
UNIT_SIZE = 32
WARP_SIZE = get_warp_size()
P23_LARGE_T_THRESHOLD = 8192
DPP_ROW_SHR_1 = 273
DPP_ROW_SHR_2 = 274
DPP_ROW_SHR_4 = 276
DPP_ROW_SHR_8 = 280
DPP_ROW_MASK = 15
DPP_BANK_MASK = 15

def _unwrap_val(v):
    """Unwrap DSL value to raw MLIR ir.Value."""
    return v.ir_value() if hasattr(v, 'ir_value') else v

def _dpp_intra_wave_prefix_sum(val, lane, WARP_SIZE):
    """inclusive prefix sum within a single wave using DPP.

    Performs 4 DPP row_shr steps (1, 2, 4, 8) for intra-row scan, then
    2 ds_bpermute steps (16, 32) for cross-row accumulation within the wave.
    Returns the inclusive prefix sum value for each lane.

    Call inside @flyc.kernel only — emits MLIR ops during tracing.
    """
    val_raw = _unwrap_val(val)
    zero_raw = _unwrap_val(fx.Int32(0))
    for shift, dpp_op, threshold in [(1, DPP_ROW_SHR_1, 1), (2, DPP_ROW_SHR_2, 2), (4, DPP_ROW_SHR_4, 4), (8, DPP_ROW_SHR_8, 8)]:
        remote = fly_rocdl.update_dpp(_moe_sorting_kernel__T.i32, zero_raw, val_raw, dpp_op, DPP_ROW_MASK, DPP_BANK_MASK, True)
        val = (lane >= fx.Int32(threshold)).select(val + fx.Int32(remote), val)
        val_raw = _unwrap_val(val)
    src_lane_16 = (lane & fx.Int32(48)) - fx.Int32(1)
    remote16 = fly_rocdl.ds_bpermute(_moe_sorting_kernel__T.i32, src_lane_16 * fx.Int32(4), val)
    val = (lane >= fx.Int32(16)).select(val + fx.Int32(remote16), val)
    if WARP_SIZE > 32:
        src_lane_32 = (lane & fx.Int32(48)) - fx.Int32(17)
        remote32 = fly_rocdl.ds_bpermute(_moe_sorting_kernel__T.i32, src_lane_32 * fx.Int32(4), val)
        val = (lane >= fx.Int32(32)).select(val + fx.Int32(remote32), val)
    return val

@flyc.jit
def _allwave_inclusive_prefix_sum(val, lane, wave, scratch_mr, NUM_WAVES, WARP_SIZE):
    """DPP intra-wave prefix sum + cross-wave LDS accumulation.

    Returns (intra_wave_val, inclusive) where intra_wave_val is the per-wave
    result (needed for total_padded computation) and inclusive is the full
    cross-wave inclusive prefix sum.
    """
    val = _dpp_intra_wave_prefix_sum(val, lane, WARP_SIZE)
    if lane == fx.Int32(WARP_SIZE - 1):
        _lds_store_raw(scratch_mr, val, wave)
    gpu.barrier()
    cross = fx.Int32(0)
    for _w in range_constexpr(NUM_WAVES - 1):
        wt = _lds_load_raw(scratch_mr, fx.Int32(_w))
        cross = (wave > fx.Int32(_w)).select(cross + wt, cross)
    return (val, val + cross)

@flyc.jit
def _zero_moe_buf_grid_stride(moe_buf_it, gid_v4, stride_v4, total_v4, oob_idx):
    """Grid-stride loop zeroing moe_buf via vectorized (4xi32) stores."""
    c_one = fx.Int32(1)
    niters = (total_v4 + stride_v4 - c_one) // stride_v4
    c_zero_v4 = fx.full(4, 0, fx.Int32)
    c4 = fx.Int32(4)
    for _z in range(fx.Int32(0), niters, fx.Int32(1)):
        idx = gid_v4 + fx.Int32(_z) * stride_v4
        valid = idx < total_v4
        fx.ptr_store(c_zero_v4, moe_buf_it + fx.Int64(valid.select(idx * c4, oob_idx)))

def _extend_prefix_sum_serial(mr, start_block, E, load_fn, store_fn):
    """Thread-0 serial extension of prefix sum for experts >= start_block.

    Reads mr[start_block], then accumulates mr[start_block+1..E] in place.
    Returns the final accumulated value (mr[E]).
    """
    prev = load_fn(mr, fx.Int32(start_block))
    for _ext in range_constexpr(start_block, E):
        cur = load_fn(mr, fx.Int32(_ext + 1))
        new_val = prev + cur
        store_fn(mr, new_val, fx.Int32(_ext + 1))
        prev = new_val
    return prev

@flyc.jit
def _write_expert_id_blocks(sorted_e_it, local_eid, blk_start, n_blks):
    """Write local_eid to sorted_expert_ids[blk_start .. blk_start+n_blks)."""
    for _jb in range(fx.Int32(0), n_blks, fx.Int32(1)):
        blk_idx = blk_start + fx.Int32(_jb)
        _gst(sorted_e_it, local_eid, blk_idx)

@flyc.jit
def _fill_sentinel_slots(sorted_ids_it, sorted_w_it, start, count, sentinel, block_size, tid, oob_idx):
    """Cooperative sentinel fill: threads fill [start, start+count) with sentinels."""
    c_zero = fx.Int32(0)
    end = start + count
    niters = (count + fx.Int32(block_size) - fx.Int32(1)) // fx.Int32(block_size)
    for _p in range(fx.Int32(0), niters, fx.Int32(1)):
        slot = start + fx.Int32(_p) * fx.Int32(block_size) + tid
        safe = (slot < end).select(slot, oob_idx)
        _gst(sorted_ids_it, sentinel, safe)
        _gst(sorted_w_it, c_zero, safe)

def _lds_load_raw(raw_ptr, idx):
    """Load i32 from an LDS pointer at i32 element offset `idx`."""
    return fx.ptr_load(raw_ptr + fx.Int64(idx))

def _lds_store_raw(raw_ptr, val, idx):
    """Store i32 to an LDS pointer at i32 element offset `idx`."""
    fx.ptr_store(val, raw_ptr + fx.Int64(idx))

def _buf_iter(tensor):
    """OOB-checked V# iterator over a global tensor."""
    return fx.get_iter(fx.rocdl.make_buffer_tensor(tensor, max_size=True))

def _i8_global_ptr(tensor):
    """Raw i8 global pointer to `tensor` for byte-addressed stores.

    Used only for the uint8 mesh scatter, which is always issued under an
    in-bounds guard (`if valid` / `if is_mine`) -- no OOB access occurs, so a
    plain LLVM store suffices (no V# descriptor needed). i8 element == 1 byte,
    so a byte offset is the element index directly (no *sizeof scaling).
    """
    i8pt = fx.PointerType.get(fx.Int8.ir_type, address_space=fx.AddressSpace.Global, alignment=1)
    return fx.inttoptr(i8pt, fx.Int64(fx.ptrtoint(fx.get_iter(tensor))))

def _gld(it, idx):
    """Scalar load at i32 element offset `idx` (OOB -> 0)."""
    return fx.ptr_load(it + fx.Int64(idx))

def _gst(it, val, idx):
    """Scalar store at i32 element offset `idx` (OOB dropped)."""
    fx.ptr_store(val, it + fx.Int64(idx))

@functools.lru_cache(maxsize=64)
def _p23_block_size(num_experts: int, tokens: int) -> int:
    """Runtime P23 block size: balance E>256 prefix path vs large-T mesh scan."""
    if num_experts <= 256:
        return 256
    if tokens > P23_LARGE_T_THRESHOLD:
        return 256
    if num_experts <= 512:
        return 512
    return 256

@functools.lru_cache(maxsize=256)
def _compile_moe_sorting_multiphase(*, num_experts: int, topk: int, unit_size: int=UNIT_SIZE, has_mask: bool=False, has_local_tokens: bool=False, k4_block: int=256):
    """Compile the multiphase MoE sorting kernels (2 or 4 kernels via HBM workspace).

    For token counts exceeding LDS capacity, uses HBM workspace:
      K1: ClearWorkspace — zero the workspace buffer
      K2: P0 scatter     — scatter topk_ids into expert mesh in HBM
      K3: P1 count       — one block per expert, count non-zero mesh cells
      K4: P23 prefix-sum + scatter — prefix-sum on counts, scatter tokens,
          fill sorted_expert_ids, zero moe_buf
      P0_v2: Fused clear+scatter+count — replaces K1+K2+K3 for T <= 2048

    Workspace layout (i32 elements):
      [0 .. ws_mesh_i32)                : uint8 expert mesh (E rows x mesh_stride bytes, packed into i32)
      [ws_mesh_i32 .. ws_mesh_i32 + E+1): expert_cumsum (E+1 i32 entries)

    Parameters
    ----------
    num_experts : int
        Number of routed experts (e.g. 256 for DeepSeek R1).
    topk : int
        Experts per token (e.g. 8).
    unit_size : int
        GEMM tile-M for padding alignment (default 32).
    """
    E = num_experts

    @flyc.jit
    def _extend_local_idx_for_extra_experts(cumsum_mr, mask_it, K4_BLOCK, E, has_mask):
        """Thread-0: write local expert indices for experts >= K4_BLOCK to cumsum_mr."""
        if has_mask:
            prev_local = _lds_load_raw(cumsum_mr, fx.Int32(K4_BLOCK - 1))
            prev_mask = _gld(mask_it, fx.Int32(K4_BLOCK - 1))
            prev_local = prev_local + prev_mask
            for _e3 in range_constexpr(K4_BLOCK, E):
                e3_mask = _gld(mask_it, fx.Int32(_e3))
                _lds_store_raw(cumsum_mr, prev_local, fx.Int32(_e3))
                prev_local = prev_local + e3_mask
        else:
            for _e3 in range_constexpr(K4_BLOCK, E):
                _lds_store_raw(cumsum_mr, fx.Int32(_e3), fx.Int32(_e3))

    @flyc.jit
    def _p23_scatter_mesh(tid, scatter_mr, ws_it, weights_it, sorted_ids_it, sorted_w_it, mask_it, my_expert, my_start, my_end, i32_mesh_stride, i32_scan_words_per_row, c_topk, K4_BLOCK, has_mask, routes_mr):
        lane = tid % WARP_SIZE
        wave = tid // WARP_SIZE
        K4_NUM_WAVES = K4_BLOCK // WARP_SIZE
        c_zero, c_one, c4 = (fx.Int32(0), fx.Int32(1), fx.Int32(4))
        c_ff, c_oob_idx = (fx.Int32(255), fx.Int32(2147483647))
        p23_bid_enabled = c_one != c_zero
        if has_mask:
            p23_bid_mask = _gld(mask_it, my_expert)
            p23_bid_enabled = p23_bid_mask != c_zero
        i32_words_per_row = i32_scan_words_per_row
        n_mesh_iters = (my_start != my_end).select((i32_words_per_row + fx.Int32(K4_BLOCK - 1)) // fx.Int32(K4_BLOCK), c_zero)
        mesh_row_i32_base = my_expert * i32_mesh_stride >> fx.Int32(2)
        for _si, state in range(fx.Int32(0), n_mesh_iters, fx.Int32(1), init=[my_start]):
            position = state[0]
            word_idx = fx.Int32(_si) * fx.Int32(K4_BLOCK) + tid
            col_valid = p23_bid_enabled & (word_idx < i32_words_per_row)
            safe_word_idx = col_valid.select(word_idx, c_zero)
            word = _gld(ws_it, mesh_row_i32_base + safe_word_idx)
            x0 = word & c_ff
            x1 = word >> fx.Int32(8) & c_ff
            x2 = word >> fx.Int32(16) & c_ff
            x3 = word >> fx.Int32(24) & c_ff
            base_col = word_idx * c4
            h0 = col_valid & (x0 != c_zero)
            h1 = col_valid & (x1 != c_zero)
            h2 = col_valid & (x2 != c_zero)
            h3 = col_valid & (x3 != c_zero)
            my_cnt = h0.select(c_one, c_zero) + h1.select(c_one, c_zero) + h2.select(c_one, c_zero) + h3.select(c_one, c_zero)
            my_pre_scan = my_cnt
            my_cnt, my_cnt_inclusive = _allwave_inclusive_prefix_sum(my_cnt, lane, wave, scatter_mr, K4_NUM_WAVES, WARP_SIZE)
            wave_offset = my_cnt_inclusive - my_cnt
            batch_total = c_zero
            for _w in range_constexpr(K4_NUM_WAVES):
                batch_total = batch_total + _lds_load_raw(scatter_mr, fx.Int32(_w))
            gpu.barrier()
            my_exclusive = my_cnt - my_pre_scan + wave_offset
            scatter_base = position + my_exclusive
            pid_0 = h0.select(x0 - c_one, c_zero) << fx.Int32(24) | base_col
            pid_1 = h1.select(x1 - c_one, c_zero) << fx.Int32(24) | base_col + c_one
            pid_2 = h2.select(x2 - c_one, c_zero) << fx.Int32(24) | base_col + fx.Int32(2)
            pid_3 = h3.select(x3 - c_one, c_zero) << fx.Int32(24) | base_col + fx.Int32(3)
            safe_slot_0 = h0.select(scatter_base, c_oob_idx)
            off1 = scatter_base + h0.select(c_one, c_zero)
            safe_slot_1 = h1.select(off1, c_oob_idx)
            off2 = off1 + h1.select(c_one, c_zero)
            safe_slot_2 = h2.select(off2, c_oob_idx)
            off3 = off2 + h2.select(c_one, c_zero)
            safe_slot_3 = h3.select(off3, c_oob_idx)
            w_val_0 = _gld(weights_it, h0.select(base_col * c_topk + h0.select(x0 - c_one, c_zero), c_zero))
            w_val_1 = _gld(weights_it, h1.select((base_col + c_one) * c_topk + h1.select(x1 - c_one, c_zero), c_zero))
            w_val_2 = _gld(weights_it, h2.select((base_col + fx.Int32(2)) * c_topk + h2.select(x2 - c_one, c_zero), c_zero))
            w_val_3 = _gld(weights_it, h3.select((base_col + fx.Int32(3)) * c_topk + h3.select(x3 - c_one, c_zero), c_zero))
            _gst(sorted_ids_it, pid_0, safe_slot_0)
            _gst(sorted_ids_it, pid_1, safe_slot_1)
            _gst(sorted_ids_it, pid_2, safe_slot_2)
            _gst(sorted_ids_it, pid_3, safe_slot_3)
            _gst(sorted_w_it, w_val_0, safe_slot_0)
            _gst(sorted_w_it, w_val_1, safe_slot_1)
            _gst(sorted_w_it, w_val_2, safe_slot_2)
            _gst(sorted_w_it, w_val_3, safe_slot_3)
            _lds_store_raw(routes_mr, fx.Int32(base_col), h0.select(safe_slot_0 - my_start, fx.Int32(FQ_MAX_ROUTES)))
            _lds_store_raw(routes_mr, fx.Int32(base_col + c_one), h1.select(safe_slot_1 - my_start, fx.Int32(FQ_MAX_ROUTES)))
            _lds_store_raw(routes_mr, fx.Int32(base_col + fx.Int32(2)), h2.select(safe_slot_2 - my_start, fx.Int32(FQ_MAX_ROUTES)))
            _lds_store_raw(routes_mr, fx.Int32(base_col + fx.Int32(3)), h3.select(safe_slot_3 - my_start, fx.Int32(FQ_MAX_ROUTES)))
            pos_next = position + batch_total
            results = (yield [pos_next])
        return results
    K1_BLOCK = 1024

    @flyc.kernel(known_block_size=[K1_BLOCK, 1, 1])
    def clear_workspace_kernel(workspace: fx.Tensor, i32_total_elems: fx.Int32):
        gid = gpu.block_idx.x * fx.Int32(K1_BLOCK) + gpu.thread_idx.x
        ws_it = _buf_iter(workspace)
        c_zero = fx.Int32(0)
        valid = gid < i32_total_elems
        _gst(ws_it, c_zero, valid.select(gid, c_zero))

    @flyc.jit
    def launch_clear_ws(workspace: fx.Tensor, i32_total_elems: fx.Int32, n_grid: fx.Int32, stream: fx.Stream=None):
        stream = stream if stream is not None else fx.Stream(None)
        launcher = clear_workspace_kernel(workspace, i32_total_elems)
        launcher.launch(grid=(n_grid, 1, 1), block=(K1_BLOCK, 1, 1), stream=stream)
    K2_BLOCK = 256

    @flyc.kernel
    def p0_scatter_kernel(topk_ids: fx.Tensor, workspace: fx.Tensor, local_tokens_tensor: fx.Tensor, i32_tokens: fx.Int32, i32_mesh_stride: fx.Int32, i32_niters: fx.Int32):
        gid = gpu.block_idx.x * fx.Int32(K2_BLOCK) + gpu.thread_idx.x
        stride = gpu.grid_dim.x * fx.Int32(K2_BLOCK)
        topk_it = _buf_iter(topk_ids)
        ws_i8 = _i8_global_ptr(workspace)
        c_zero = fx.Int32(0)
        c_topk = fx.Int32(topk)
        c_one = fx.Int32(1)
        tokens_ = i32_tokens
        if has_local_tokens:
            ltok_it = _buf_iter(local_tokens_tensor)
            tokens_ = _gld(ltok_it, fx.Int32(0))
        total = tokens_ * c_topk
        for _i in range(fx.Int32(0), i32_niters, fx.Int32(1)):
            flat = gid + fx.Int32(_i) * stride
            valid = flat < total
            safe_flat = valid.select(flat, c_zero)
            token_id = safe_flat // c_topk
            topk_slot = safe_flat % c_topk
            eid = _gld(topk_it, safe_flat)
            valid = valid & (eid >= c_zero) & (eid < fx.Int32(E))
            byte_offset = eid * i32_mesh_stride + token_id
            val_i8 = fx.Int32(topk_slot + c_one).to(fx.Int8)
            if valid:
                ws_i8[byte_offset] = val_i8

    @flyc.jit
    def launch_p0(topk_ids: fx.Tensor, workspace: fx.Tensor, local_tokens_tensor: fx.Tensor, i32_tokens: fx.Int32, i32_mesh_stride: fx.Int32, i32_niters: fx.Int32, n_grid: fx.Int32, stream: fx.Stream=None):
        stream = stream if stream is not None else fx.Stream(None)
        launcher = p0_scatter_kernel(topk_ids, workspace, local_tokens_tensor, i32_tokens, i32_mesh_stride, i32_niters)
        launcher.launch(grid=(n_grid, 1, 1), block=(K2_BLOCK, 1, 1), stream=stream)
    K3_BLOCK = 256
    K3_NUM_WAVES = K3_BLOCK // WARP_SIZE
    K3_VEC_WIDTH = 4
    K3_WORDS_PER_ITER = K3_BLOCK * K3_VEC_WIDTH
    K3_WORDS_PER_ITER_LOG2 = K3_WORDS_PER_ITER.bit_length() - 1

    @fx.struct
    class P1SharedStorage:
        reduce: fx.Array[fx.Int32, K3_NUM_WAVES, 16]

    @flyc.kernel
    def p1_count_kernel(workspace: fx.Tensor, expert_mask_tensor: fx.Tensor, local_tokens_tensor: fx.Tensor, i32_tokens: fx.Int32, i32_mesh_stride: fx.Int32, i32_mesh_size: fx.Int32):
        eid = gpu.block_idx.x
        tid = gpu.thread_idx.x
        lane = tid % WARP_SIZE
        wave = tid // WARP_SIZE
        ws_it = _buf_iter(workspace)
        c_zero = fx.Int32(0)
        c_one = fx.Int32(1)
        c_ff = fx.Int32(255)
        reduce_mr = fx.SharedAllocator().allocate(P1SharedStorage).peek().reduce.ptr
        tokens_ = i32_tokens
        if has_local_tokens:
            ltok_it = _buf_iter(local_tokens_tensor)
            tokens_ = _gld(ltok_it, fx.Int32(0))
        mesh_row_i32_base = eid * i32_mesh_stride >> fx.Int32(2)
        i32_scan_words_per_row = tokens_ + fx.Int32(3) >> fx.Int32(2)
        n_iters = i32_scan_words_per_row + fx.Int32(K3_WORDS_PER_ITER - 1) >> fx.Int32(K3_WORDS_PER_ITER_LOG2)
        if has_mask:
            mask_it = _buf_iter(expert_mask_tensor)
            p1_mask = _gld(mask_it, eid)
            p1_is_local = p1_mask != c_zero
            p1_should_zero = ~p1_is_local & (tid == c_zero)
            _gst(ws_it, c_zero, p1_should_zero.select(i32_mesh_size + eid, fx.Int32(2147483647)))
            n_iters = p1_is_local.select(n_iters, c_zero)
        for _i, state in range(fx.Int32(0), n_iters, fx.Int32(1), init=[c_zero]):
            cnt_so_far = state[0]
            word_base = fx.Int32(_i) * fx.Int32(K3_WORDS_PER_ITER) + tid * fx.Int32(K3_VEC_WIDTH)
            valid = word_base < i32_scan_words_per_row
            safe_addr = mesh_row_i32_base + valid.select(word_base, c_zero)
            vec4 = fx.ptr_load(ws_it + fx.Int64(safe_addr), result_type=_moe_sorting_kernel__T.i32x4)
            iter_cnt = c_zero
            for _wi in range_constexpr(K3_VEC_WIDTH):
                word = Vec(vec4)[_wi]
                word_valid = valid & (word_base + fx.Int32(_wi) < i32_scan_words_per_row)
                b0 = word & c_ff
                b1 = word >> fx.Int32(8) & c_ff
                b2 = word >> fx.Int32(16) & c_ff
                b3 = word >> fx.Int32(24) & c_ff
                nz0 = word_valid.select((b0 != c_zero).select(c_one, c_zero), c_zero)
                nz1 = word_valid.select((b1 != c_zero).select(c_one, c_zero), c_zero)
                nz2 = word_valid.select((b2 != c_zero).select(c_one, c_zero), c_zero)
                nz3 = word_valid.select((b3 != c_zero).select(c_one, c_zero), c_zero)
                iter_cnt = iter_cnt + nz0 + nz1 + nz2 + nz3
            new_cnt = cnt_so_far + iter_cnt
            results = (yield [new_cnt])
        cnt = results
        width_ws = fx.Int32(WARP_SIZE)
        for sh in range_constexpr(int.bit_length(WARP_SIZE) - 1):
            off = fx.Int32(1 << sh)
            peer = cnt.shuffle_xor(off, width_ws)
            cnt = cnt + peer
        is_lane0 = lane == c_zero
        if is_lane0:
            _lds_store_raw(reduce_mr, cnt, wave)
        gpu.barrier()
        is_t0 = tid == c_zero
        total = c_zero
        for _w in range_constexpr(K3_NUM_WAVES):
            total = total + _lds_load_raw(reduce_mr, fx.Int32(_w))
        cs_offset = i32_mesh_size + eid
        c_oob_idx = fx.Int32(2147483647)
        safe_cs = is_t0.select(cs_offset, c_oob_idx)
        _gst(ws_it, total, safe_cs)

    @flyc.jit
    def launch_p1(workspace: fx.Tensor, expert_mask_tensor: fx.Tensor, local_tokens_tensor: fx.Tensor, i32_tokens: fx.Int32, i32_mesh_stride: fx.Int32, i32_mesh_size: fx.Int32, stream: fx.Stream=None):
        stream = stream if stream is not None else fx.Stream(None)
        launcher = p1_count_kernel(workspace, expert_mask_tensor, local_tokens_tensor, i32_tokens, i32_mesh_stride, i32_mesh_size)
        launcher.launch(grid=(E, 1, 1), block=(K3_BLOCK, 1, 1), stream=stream)
    P0V2_BLOCK = 512
    P0V2_NUM_WAVES = P0V2_BLOCK // WARP_SIZE
    _p0v2_topk_is_po2 = topk & topk - 1 == 0 and topk > 0
    _p0v2_topk_log2 = topk.bit_length() - 1 if _p0v2_topk_is_po2 else 0

    @fx.struct
    class P0V2SharedStorage:
        reduce: fx.Array[fx.Int32, P0V2_NUM_WAVES, 16]

    @flyc.kernel(known_block_size=[P0V2_BLOCK, 1, 1])
    def p0v2_kernel(topk_ids: fx.Tensor, workspace: fx.Tensor, expert_mask_tensor: fx.Tensor, local_tokens_tensor: fx.Tensor, i32_tokens: fx.Int32, i32_mesh_stride: fx.Int32, i32_mesh_size: fx.Int32, q_x: fx.Tensor, q_a1: fx.Tensor, i32_scratch_base: fx.Int32):
        eid = gpu.block_idx.x
        tid = gpu.thread_idx.x
        lane = tid % WARP_SIZE
        wave = tid // WARP_SIZE
        ws_it = _buf_iter(workspace)
        ws_i8 = _i8_global_ptr(workspace)
        mask_it = _buf_iter(expert_mask_tensor)
        topk_it = _buf_iter(topk_ids)
        c_zero = fx.Int32(0)
        c_oob = fx.Int32(2147483647)
        c_one = fx.Int32(1)
        c_ff = fx.Int32(255)
        c_topk = fx.Int32(topk)
        c_block = fx.Int32(P0V2_BLOCK)
        reduce_mr = fx.SharedAllocator().allocate(P0V2SharedStorage).peek().reduce.ptr
        if eid < i32_tokens:
            _fq_quant_token(eid, tid, q_x, q_a1, ws_it, i32_scratch_base)
        mesh_row_i32_base = eid * i32_mesh_stride >> fx.Int32(2)
        i32_words_per_row = i32_mesh_stride >> 2
        tokens_ = i32_tokens
        if has_local_tokens:
            ltok_it = _buf_iter(local_tokens_tensor)
            tokens_ = _gld(ltok_it, fx.Int32(0))
        i32_scan_words_per_row = tokens_ + fx.Int32(3) >> fx.Int32(2)
        clear_niters = i32_words_per_row + fx.Int32(P0V2_BLOCK - 1) >> 9
        total_assignments = tokens_ * c_topk
        scatter_niters = total_assignments + fx.Int32(P0V2_BLOCK - 1) >> fx.Int32(9)
        count_niters = i32_scan_words_per_row + fx.Int32(P0V2_BLOCK - 1) >> fx.Int32(9)
        is_local_expert = c_one != c_zero
        if has_mask:
            m_val = _gld(mask_it, eid)
            is_local_expert = m_val != c_zero
            should_write_zero = ~is_local_expert & (tid == c_zero)
            _gst(ws_it, c_zero, should_write_zero.select(i32_mesh_size + eid, c_oob))
            clear_niters = is_local_expert.select(clear_niters, c_zero)
            scatter_niters = is_local_expert.select(scatter_niters, c_zero)
            count_niters = is_local_expert.select(count_niters, c_zero)
        for _ci in range(fx.Int32(0), clear_niters, fx.Int32(1)):
            word_idx = fx.Int32(_ci) * c_block + tid
            valid = word_idx < i32_words_per_row
            safe_idx = mesh_row_i32_base + valid.select(word_idx, c_zero)
            _gst(ws_it, c_zero, valid.select(safe_idx, c_oob))
        gpu.barrier()
        for _si in range(fx.Int32(0), scatter_niters, fx.Int32(1)):
            flat = fx.Int32(_si) * c_block + tid
            valid = flat < total_assignments
            safe_flat = valid.select(flat, c_zero)
            token_id = safe_flat >> fx.Int32(_p0v2_topk_log2) if _p0v2_topk_is_po2 else safe_flat // c_topk
            topk_slot = safe_flat & fx.Int32(topk - 1) if _p0v2_topk_is_po2 else safe_flat % c_topk
            expert_id = _gld(topk_it, safe_flat)
            is_mine = valid & (expert_id == eid)
            byte_offset = eid * i32_mesh_stride + token_id
            val_i8 = fx.Int32(is_mine.select(topk_slot + c_one, c_zero)).to(fx.Int8)
            if is_mine:
                ws_i8[byte_offset] = val_i8
        gpu.barrier()
        for _ki, state in range(fx.Int32(0), count_niters, fx.Int32(1), init=[c_zero]):
            cnt_so_far = state[0]
            word_base = fx.Int32(_ki) * c_block + tid
            valid = word_base < i32_scan_words_per_row
            safe_addr = mesh_row_i32_base + valid.select(word_base, c_zero)
            word = _gld(ws_it, safe_addr)
            b0 = word & c_ff
            b1 = word >> fx.Int32(8) & c_ff
            b2 = word >> fx.Int32(16) & c_ff
            b3 = word >> fx.Int32(24) & c_ff
            nz0 = valid.select((b0 != c_zero).select(c_one, c_zero), c_zero)
            nz1 = valid.select((b1 != c_zero).select(c_one, c_zero), c_zero)
            nz2 = valid.select((b2 != c_zero).select(c_one, c_zero), c_zero)
            nz3 = valid.select((b3 != c_zero).select(c_one, c_zero), c_zero)
            iter_cnt = nz0 + nz1 + nz2 + nz3
            new_cnt = cnt_so_far + iter_cnt
            results = (yield [new_cnt])
        cnt = results
        width_ws = fx.Int32(WARP_SIZE)
        for sh in range_constexpr(int.bit_length(WARP_SIZE) - 1):
            off = fx.Int32(1 << sh)
            peer = cnt.shuffle_xor(off, width_ws)
            cnt = cnt + peer
        is_lane0 = lane == c_zero
        if is_lane0:
            _lds_store_raw(reduce_mr, cnt, wave)
        gpu.barrier()
        is_t0 = tid == c_zero
        total = c_zero
        for _w in range_constexpr(P0V2_NUM_WAVES):
            total = total + _lds_load_raw(reduce_mr, fx.Int32(_w))
        cs_offset = i32_mesh_size + eid
        c_oob_idx = fx.Int32(2147483647)
        safe_cs = is_t0.select(cs_offset, c_oob_idx)
        _gst(ws_it, total, safe_cs)

    @flyc.jit
    def launch_p0v2(topk_ids: fx.Tensor, workspace: fx.Tensor, expert_mask_tensor: fx.Tensor, local_tokens_tensor: fx.Tensor, i32_tokens: fx.Int32, i32_mesh_stride: fx.Int32, i32_mesh_size: fx.Int32, stream: fx.Stream=None):
        stream = stream if stream is not None else fx.Stream(None)
        launcher = p0v2_kernel(topk_ids, workspace, expert_mask_tensor, local_tokens_tensor, i32_tokens, i32_mesh_stride, i32_mesh_size)
        launcher.launch(grid=(E, 1, 1), block=(P0V2_BLOCK, 1, 1), stream=stream)
    K4_BLOCK = k4_block
    K4_NUM_WAVES = K4_BLOCK // WARP_SIZE
    k4_smem_cols = max(E + 1, K4_BLOCK + 1)

    @fx.struct
    class K4SharedStorage:
        cumsum: fx.Array[fx.Int32, k4_smem_cols, 16]
        scatter: fx.Array[fx.Int32, K4_NUM_WAVES, 16]
        routes: fx.Array[fx.Int32, FQ_MAX_ROUTES + 1, 16]

    @flyc.kernel(known_block_size=[K4_BLOCK, 1, 1])
    def p23_kernel(workspace: fx.Tensor, topk_weights_tensor: fx.Tensor, sorted_token_ids: fx.Tensor, sorted_weights_out: fx.Tensor, sorted_expert_ids: fx.Tensor, num_valid_ids: fx.Tensor, moe_buf: fx.Tensor, expert_mask_tensor: fx.Tensor, local_tokens_tensor: fx.Tensor, i32_tokens: fx.Int32, i32_mesh_stride: fx.Int32, i32_mesh_size: fx.Int32, i32_moe_buf_elems: fx.Int32, q_scale: fx.Tensor, i32_scratch_base: fx.Int32):
        bid = gpu.block_idx.x
        tid = gpu.thread_idx.x
        lane = tid % WARP_SIZE
        wave = tid // WARP_SIZE
        c_zero = fx.Int32(0)
        c_one = fx.Int32(1)
        c_E = fx.Int32(E)
        c_unit = fx.Int32(unit_size)
        c_topk = fx.Int32(topk)
        c_sentinel = fx.Int32(topk << 24)
        c_oob_idx = fx.Int32(2147483647)
        ws_it = _buf_iter(workspace)
        weights_it = _buf_iter(topk_weights_tensor)
        sorted_ids_it = _buf_iter(sorted_token_ids)
        sorted_w_it = _buf_iter(sorted_weights_out)
        mask_it = _buf_iter(expert_mask_tensor)
        lds = fx.SharedAllocator().allocate(K4SharedStorage).peek()
        cumsum_mr = lds.cumsum.ptr
        scatter_mr = lds.scatter.ptr
        routes_mr = lds.routes.ptr
        is_sort_block = bid < c_E
        is_zero_block = bid >= c_E
        if is_zero_block:
            moe_buf_it = _buf_iter(moe_buf)
            zero_gid_v4 = (bid - c_E) * fx.Int32(K4_BLOCK) + tid
            zero_stride_v4 = (gpu.grid_dim.x - c_E) * fx.Int32(K4_BLOCK)
            _zero_moe_buf_grid_stride(moe_buf_it, zero_gid_v4, zero_stride_v4, i32_moe_buf_elems >> 2, c_oob_idx)
        if is_sort_block:
            my_expert = bid
            tokens_ = i32_tokens
            if has_local_tokens:
                ltok_it = _buf_iter(local_tokens_tensor)
                tokens_ = _gld(ltok_it, fx.Int32(0))
            if tid == c_zero:
                _lds_store_raw(cumsum_mr, c_zero, c_zero)
            my_mask_val = c_one
            if has_mask:
                tid_has_expert = tid < c_E
                my_mask_val = _gld(mask_it, tid_has_expert.select(tid, c_zero))
                my_mask_val = tid_has_expert.select(my_mask_val, c_zero)
            for _chunk in range_constexpr(0, E, K4_BLOCK):
                expert_idx = fx.Int32(_chunk) + tid
                tid_valid_expert = expert_idx < c_E
                ws_cs_addr = i32_mesh_size + tid_valid_expert.select(expert_idx, c_zero)
                raw_cnt = _gld(ws_it, ws_cs_addr)
                raw_cnt = tid_valid_expert.select(raw_cnt, c_zero)
                blocks = (raw_cnt + c_unit - c_one) // c_unit
                padded = (raw_cnt == c_zero).select(c_zero, blocks * c_unit)
                if has_mask:
                    chunk_mask = _gld(mask_it, tid_valid_expert.select(expert_idx, c_zero))
                    chunk_mask = tid_valid_expert.select(chunk_mask, c_zero)
                    padded = (chunk_mask == c_zero).select(c_zero, padded)
                raw_store_idx = expert_idx + c_one
                oob = raw_store_idx >= fx.Int32(k4_smem_cols)
                safe_store_idx = oob.select(c_zero, raw_store_idx)
                safe_store_val = oob.select(c_zero, padded)
                _lds_store_raw(cumsum_mr, safe_store_val, safe_store_idx)
            gpu.barrier()
            val = _lds_load_raw(cumsum_mr, tid + c_one)
            val, inclusive_prefix = _allwave_inclusive_prefix_sum(val, lane, wave, scatter_mr, K4_NUM_WAVES, WARP_SIZE)
            total_padded = c_zero
            for _w in range_constexpr(K4_NUM_WAVES):
                total_padded = total_padded + _lds_load_raw(scatter_mr, fx.Int32(_w))
            _lds_store_raw(cumsum_mr, inclusive_prefix, tid + c_one)
            gpu.barrier()
            if E > K4_BLOCK:
                if tid == c_zero:
                    total_padded = _extend_prefix_sum_serial(cumsum_mr, K4_BLOCK, E, _lds_load_raw, _lds_store_raw)
                gpu.barrier()
                total_padded = _lds_load_raw(cumsum_mr, c_E)
            my_start = _lds_load_raw(cumsum_mr, my_expert)
            my_end = _lds_load_raw(cumsum_mr, my_expert + c_one)
            local_idx_p23 = tid
            if has_mask:
                _, p23_mask_inclusive = _allwave_inclusive_prefix_sum(my_mask_val, lane, wave, scatter_mr, K4_NUM_WAVES, WARP_SIZE)
                local_idx_p23 = p23_mask_inclusive - my_mask_val
            if (bid == c_zero) & (tid == c_zero):
                nvalid_it = _buf_iter(num_valid_ids)
                _gst(nvalid_it, total_padded, c_zero)
                _gst(nvalid_it, tokens_, c_one)
            _lds_store_raw(cumsum_mr, local_idx_p23, tid)
            if E > K4_BLOCK:
                gpu.barrier()
                if tid == c_zero:
                    _extend_local_idx_for_extra_experts(cumsum_mr, mask_it, K4_BLOCK, E, has_mask)
            gpu.barrier()
            my_local_idx = _lds_load_raw(cumsum_mr, my_expert)
            sorted_e_it = _buf_iter(sorted_expert_ids)
            blk_start = my_start // c_unit
            blk_end = my_end // c_unit
            _write_expert_id_blocks(sorted_e_it, my_local_idx, blk_start, blk_end - blk_start)
            i32_scan_words_per_row = tokens_ + fx.Int32(3) >> fx.Int32(2)
            scatter_end_pos_t0 = _p23_scatter_mesh(tid, scatter_mr, ws_it, weights_it, sorted_ids_it, sorted_w_it, mask_it, my_expert, my_start, my_end, i32_mesh_stride, i32_scan_words_per_row, c_topk, K4_BLOCK, has_mask, routes_mr)
            gpu.barrier()
            n_routes = scatter_end_pos_t0 - my_start
            n_route_words = n_routes * fx.Int32(FQ_SCALE_WORDS)
            q_scale_i8 = _i8_global_ptr(q_scale)
            n_copy_iters = (n_route_words + fx.Int32(K4_BLOCK - 1)) // fx.Int32(K4_BLOCK)
            for _qi in range(fx.Int32(0), n_copy_iters, fx.Int32(1)):
                q_idx = fx.Int32(_qi) * fx.Int32(K4_BLOCK) + tid
                if q_idx < n_route_words:
                    q_r = q_idx // fx.Int32(FQ_SCALE_WORDS)
                    q_w = q_idx % fx.Int32(FQ_SCALE_WORDS)
                    q_tok = _lds_load_raw(routes_mr, q_r)
                    _fq_copy_word(ws_it, q_scale_i8, i32_scratch_base, q_tok, my_start + q_r, q_w)
            _fill_sentinel_slots(sorted_ids_it, sorted_w_it, scatter_end_pos_t0, my_end - scatter_end_pos_t0, c_sentinel | i32_tokens, K4_BLOCK, tid, c_oob_idx)

    @flyc.jit
    def launch_p23(workspace: fx.Tensor, topk_weights_tensor: fx.Tensor, sorted_token_ids: fx.Tensor, sorted_weights_out: fx.Tensor, sorted_expert_ids: fx.Tensor, num_valid_ids_out: fx.Tensor, moe_buf: fx.Tensor, expert_mask_tensor: fx.Tensor, local_tokens_tensor: fx.Tensor, i32_tokens: fx.Int32, i32_mesh_stride: fx.Int32, i32_mesh_size: fx.Int32, i32_moe_buf_elems: fx.Int32, n_grid: fx.Int32, stream: fx.Stream=None):
        stream = stream if stream is not None else fx.Stream(None)
        launcher = p23_kernel(workspace, topk_weights_tensor, sorted_token_ids, sorted_weights_out, sorted_expert_ids, num_valid_ids_out, moe_buf, expert_mask_tensor, local_tokens_tensor, i32_tokens, i32_mesh_stride, i32_mesh_size, i32_moe_buf_elems)
        launcher.launch(grid=(n_grid, 1, 1), block=(K4_BLOCK, 1, 1), stream=stream)

    @flyc.jit
    def launch_p0v2_p23(topk_ids: fx.Tensor, workspace: fx.Tensor, topk_weights_tensor: fx.Tensor, sorted_token_ids: fx.Tensor, sorted_weights_out: fx.Tensor, sorted_expert_ids: fx.Tensor, num_valid_ids_out: fx.Tensor, moe_buf: fx.Tensor, expert_mask_tensor: fx.Tensor, local_tokens_tensor: fx.Tensor, i32_tokens: fx.Int32, i32_mesh_stride: fx.Int32, i32_mesh_size: fx.Int32, i32_moe_buf_elems: fx.Int32, n_grid_p23: fx.Int32, q_x: fx.Tensor, q_a1: fx.Tensor, q_scale: fx.Tensor, i32_scratch_base: fx.Int32, stream: fx.Stream=None):
        stream = stream if stream is not None else fx.Stream(None)
        l1 = p0v2_kernel(topk_ids, workspace, expert_mask_tensor, local_tokens_tensor, i32_tokens, i32_mesh_stride, i32_mesh_size, q_x, q_a1, i32_scratch_base)
        l1.launch(grid=(E, 1, 1), block=(P0V2_BLOCK, 1, 1), stream=stream)
        l2 = p23_kernel(workspace, topk_weights_tensor, sorted_token_ids, sorted_weights_out, sorted_expert_ids, num_valid_ids_out, moe_buf, expert_mask_tensor, local_tokens_tensor, i32_tokens, i32_mesh_stride, i32_mesh_size, i32_moe_buf_elems, q_scale, i32_scratch_base)
        l2.launch(grid=(n_grid_p23, 1, 1), block=(K4_BLOCK, 1, 1), stream=stream)

    @flyc.jit
    def launch_4k_fused(topk_ids: fx.Tensor, workspace: fx.Tensor, topk_weights_tensor: fx.Tensor, sorted_token_ids: fx.Tensor, sorted_weights_out: fx.Tensor, sorted_expert_ids: fx.Tensor, num_valid_ids_out: fx.Tensor, moe_buf: fx.Tensor, expert_mask_tensor: fx.Tensor, local_tokens_tensor: fx.Tensor, i32_tokens: fx.Int32, i32_mesh_stride: fx.Int32, i32_mesh_size: fx.Int32, i32_moe_buf_elems: fx.Int32, i32_ws_total: fx.Int32, i32_p0_niters: fx.Int32, n_grid_k1: fx.Int32, n_grid_k2: fx.Int32, n_grid_p23: fx.Int32, stream: fx.Stream=None):
        stream = stream if stream is not None else fx.Stream(None)
        l1 = clear_workspace_kernel(workspace, i32_ws_total)
        l1.launch(grid=(n_grid_k1, 1, 1), block=(K1_BLOCK, 1, 1), stream=stream)
        l2 = p0_scatter_kernel(topk_ids, workspace, local_tokens_tensor, i32_tokens, i32_mesh_stride, i32_p0_niters)
        l2.launch(grid=(n_grid_k2, 1, 1), block=(K2_BLOCK, 1, 1), stream=stream)
        l3 = p1_count_kernel(workspace, expert_mask_tensor, local_tokens_tensor, i32_tokens, i32_mesh_stride, i32_mesh_size)
        l3.launch(grid=(E, 1, 1), block=(K3_BLOCK, 1, 1), stream=stream)
        l4 = p23_kernel(workspace, topk_weights_tensor, sorted_token_ids, sorted_weights_out, sorted_expert_ids, num_valid_ids_out, moe_buf, expert_mask_tensor, local_tokens_tensor, i32_tokens, i32_mesh_stride, i32_mesh_size, i32_moe_buf_elems)
        l4.launch(grid=(n_grid_p23, 1, 1), block=(K4_BLOCK, 1, 1), stream=stream)
    return (launch_clear_ws, launch_p0, launch_p1, launch_p23, launch_p0v2, launch_p0v2_p23, launch_4k_fused)

# ---- inlined: mixed_moe_gemm_2stage_common ----
"""MoE GEMM stage1/stage2 kernel implementations (FlyDSL MFMA FP8/FP16/FP4).

This module contains the **kernel builder code** for:
- `moe_gemm1` (stage1, with silu/swiglu activation)
- `moe_gemm2` (stage2)

It is extracted from `tests/kernels/test_moe_gemm.py` so that:
- `kernels/` holds the implementation
- `tests/` holds correctness/perf harnesses

Mixed-precision support (a_dtype x b_dtype):
- fp8 x fp8, fp8 x fp4 (A8W4 on gfx950), fp4 x fp4,
  fp16 x fp16, int8 x int4, ...

A8W4 path is selected by `a_dtype='fp8', b_dtype='fp4'` plus
`gate_mode=GateMode.INTERLEAVE` + `a_scale_one=True` in stage1.
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.compiler.mlir_utils import convert_to_mlir_attr
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T as _mixed_moe_gemm_2stage_common__T
from flydsl.runtime.device import get_rocm_arch as get_hip_arch

def _barrier(vmcnt=63, lgkmcnt=63):
    """Emit s_waitcnt + s_barrier via inline asm.

    Bypasses LLVM SIInsertWaitcnts which would insert a conservative
    s_waitcnt vmcnt(0) lgkmcnt(0) before every S_BARRIER MI.
    """
    parts = []
    needs_waitcnt = vmcnt < 63 or lgkmcnt < 63
    if needs_waitcnt:
        wc = []
        if vmcnt < 63:
            wc.append(f'vmcnt({vmcnt})')
        if lgkmcnt < 63:
            wc.append(f'lgkmcnt({lgkmcnt})')
        parts.append('s_waitcnt ' + ' '.join(wc))
    parts.append('s_barrier')
    llvm.InlineAsmOp(res=None, operands_=[], asm_string='\n'.join(parts), constraints='', has_side_effects=True, is_align_stack=False)
barrier = _barrier

def _idx_to_fly_ptr(idx_val, value, alignment):
    """Build a typed global pointer with the access's proven byte alignment."""
    value_type = fx.as_ir_value(value).type
    elem_type = getattr(value_type, 'element_type', value_type)
    ptr_ty = fx.PointerType.get(elem_type, fx.AddressSpace.Global, alignment)
    return fx.inttoptr(ptr_ty, fx.Int64(idx_val))

def compile_mixed_moe_gemm1_common(*, model_dim: int, inter_dim: int, experts: int, topk: int, tile_m: int, tile_n: int, tile_k: int, doweight_stage1: bool, a_dtype: str='fp8', b_dtype: str='fp4', out_dtype: str='f16', act: str='silu', use_cshuffle_epilog: bool | None=None, enable_bias: bool=False, model_dim_pad: int=0, inter_dim_pad: int=0, persist_m: int=1, use_async_copy: bool=False, waves_per_eu: int=4, k_batch: int=1, b_nt: int=0, gate_mode: GateMode=GateMode.SEPARATED, a_scale_one: bool=False, xcd_swizzle: int=0, k_wave: int=1, shared_expert_id: int | None=None, clamp_shared: bool=True, v2_output_layout: bool=False, n_rotate: bool=False):
    """Compile stage1 kernel: act(X @ W_gate.T, X @ W_up.T) -> [tokens*topk, inter_dim]."""
    heterogeneous_b = shared_expert_id is not None
    if heterogeneous_b and shared_expert_id != experts - 1:
        raise ValueError(f'FHMoE stage1 requires shared_expert_id == experts - 1; got shared_expert_id={shared_expert_id!r} and experts={experts!r}')
    if heterogeneous_b and (not clamp_shared) and (act != 'silu'):
        raise ValueError("clamp_shared=False is supported only with act='silu'")
    gpu_arch = get_hip_arch()

    def _al(x, a):
        return (int(x) + int(a) - 1) // int(a) * int(a)
    if a_dtype not in ('fp8', 'fp4'):
        raise ValueError(f"a_dtype must be one of ('fp8','fp4'), got {a_dtype!r}")
    if b_dtype not in ('fp8', 'fp4'):
        raise ValueError(f"b_dtype must be one of ('fp8','fp4'), got {b_dtype!r}")
    is_f8_a = a_dtype == 'fp8'
    is_f4_a = a_dtype == 'fp4'
    is_f4_b = b_dtype == 'fp4'
    is_f8_b = b_dtype == 'fp8'
    sort_block_m = tile_m
    num_waves = min(4, tile_n // 32)
    num_n_waves = num_waves
    num_waves_total = num_n_waves * k_wave
    a_load_threads = num_n_waves * 64
    total_threads = num_waves_total * 64
    pack_M = 1 if tile_m < 32 else 2
    n_per_wave = tile_n // num_waves
    pack_N = min(2, n_per_wave // 16)
    pack_K = 2
    scale_mn_pack = 2
    elem_bytes = 1
    a_elem_bytes = 1
    b_elem_bytes = 1
    tile_k_bytes = int(tile_k) * int(a_elem_bytes)
    a_elem_vec_pack = 2 if is_f4_a else 1
    cbsz = 0 if is_f8_a else 4
    blgp = 0 if is_f8_b else 4
    b_byte_div = 2 if is_f4_b else 1
    b_cells_per_ku = 2 if is_f8_b else 1
    if tile_k_bytes % 64 != 0:
        raise ValueError(f'tile_k_bytes must be divisible by 64, got {tile_k_bytes}')
    out_s = str(out_dtype).strip().lower()
    out_is_f32 = out_s in ('f32', 'fp32', 'float')
    out_is_bf16 = out_s in ('bf16', 'bfloat16')

    def x_elem_type():
        if is_f4_b:
            return default_f8_type() if is_f8_a else _mixed_moe_gemm_2stage_common__T.i8
        return default_f8_type()

    def w_elem_type():
        if is_f4_b:
            return _mixed_moe_gemm_2stage_common__T.i8
        return default_f8_type()

    def out_elem():
        return _mixed_moe_gemm_2stage_common__T.f32 if out_is_f32 else _mixed_moe_gemm_2stage_common__T.bf16 if out_is_bf16 else _mixed_moe_gemm_2stage_common__T.f16

    def load_bias_scalar(bias_rsrc, offset):
        return _ns_buffer_ops.buffer_load(bias_rsrc, offset, vec_width=1, dtype=_mixed_moe_gemm_2stage_common__T.f32)
    mock_gate_only = gate_mode is GateMode.MOCK_GATE_ONLY
    gate_up_interleave = gate_mode is GateMode.INTERLEAVE
    gate_only = gate_mode is GateMode.GATE_ONLY
    is_splitk = k_batch > 1
    if mock_gate_only and (not is_splitk):
        raise ValueError('mock_gate_only requires k_batch > 1 (split-K)')
    if is_splitk:
        k_per_batch = model_dim // k_batch
        assert model_dim % k_batch == 0, f'model_dim={model_dim} not divisible by k_batch={k_batch}'
        assert k_per_batch % tile_k == 0, f'K_per_batch={k_per_batch} not divisible by tile_k={tile_k}'
        out_dtype = 'bf16'
    else:
        k_per_batch = model_dim
    k_dim = k_per_batch
    if k_wave > 1:
        if k_dim % k_wave != 0:
            raise ValueError(f'model_dim={k_dim} not divisible by k_wave={k_wave}')
        klen = k_dim // k_wave
        if klen % tile_k != 0:
            raise ValueError(f'K per group={klen} not divisible by tile_k={tile_k}')
    else:
        klen = k_dim
    bytes_x_per_tile = int(tile_m) * int(tile_k) * int(a_elem_bytes)
    if bytes_x_per_tile % a_load_threads != 0:
        raise ValueError(f'tile_m*tile_k*elem_bytes must be divisible by {a_load_threads}')
    bytes_per_thread_x = bytes_x_per_tile // a_load_threads
    lds_stride = tile_k
    _use_cshuffle_epilog = True
    need_fp4 = out_dtype == 'fp4'
    need_fp8 = out_dtype == 'fp8'
    need_quant = need_fp4 or need_fp8
    need_sort = need_quant
    fp4q_tag = '_fp4q' if need_fp4 else ''
    fp8q_tag = '_fp8q' if need_fp8 else ''
    sort_tag = '_sort' if need_sort else ''
    async_tag = '_async' if use_async_copy else ''
    sk_tag = f'_sk{k_batch}' if is_splitk else ''
    kw_tag = f'_kw{k_wave}' if k_wave > 1 else ''
    go_tag = '_go' if mock_gate_only else ''
    gui_tag = '_gui' if gate_up_interleave else ''
    as1_tag = '_as1' if a_scale_one else ''
    xcd_tag = f'_xcd{xcd_swizzle}' if xcd_swizzle > 0 else ''
    v2out_tag = '_v2out' if v2_output_layout else ''
    act_tag = '' if act == 'silu' else f'_{act}'
    heterogeneous_tag = f'_shared_fp8_e{shared_expert_id}' if heterogeneous_b else ''
    shared_clamp_tag = '_shared_noclamp' if heterogeneous_b and (not clamp_shared) else ''
    kernel_version = 35 if heterogeneous_b and is_f8_b else 34 if heterogeneous_b else 33
    rot_tag = '_nxor' if n_rotate else ''
    module_name = f'mfma_moe1_silu_mul_a{a_dtype}_w{b_dtype}_{out_s}_t{tile_m}x{tile_n}x{tile_k}_pm{persist_m}{fp4q_tag}{fp8q_tag}{sort_tag}{async_tag}{sk_tag}{kw_tag}{go_tag}{gui_tag}{as1_tag}{xcd_tag}{act_tag}{v2out_tag}{heterogeneous_tag}{shared_clamp_tag}{rot_tag}_v{kernel_version}_w{waves_per_eu}'.replace('-', '_')
    cshuffle_elem_bytes = 4 if need_quant else 4 if out_is_f32 else 2
    single_x_bytes = int(tile_m) * int(lds_stride) * int(a_elem_bytes)
    x_region_bytes = k_wave * single_x_bytes
    lds_out_bytes = cshuffle_elem_bytes * int(tile_m) * int(tile_n) if _use_cshuffle_epilog else 0
    lds_tid_bytes = int(tile_m) * 4
    single_x_bytes if a_elem_bytes == 1 else single_x_bytes // 2
    GLOBAL_ALIGN = 1024
    std_pong = max(x_region_bytes, lds_out_bytes) + lds_tid_bytes
    std_ping = x_region_bytes
    std_pong_aligned = _al(std_pong, 128)
    std_total = _al(std_pong_aligned, GLOBAL_ALIGN) + _al(std_ping, 128)
    lds_limit = {'gfx950': 163840, 'gfx942': 65536}.get(gpu_arch, 0)
    split_lds_out = k_wave == 1 and lds_limit > 0 and (lds_out_bytes > 0) and (std_total > lds_limit) and (num_waves >= 2)
    if split_lds_out:
        half_out_bytes = cshuffle_elem_bytes * int(tile_m) * (int(tile_n) // 2)
        pong_buffer_bytes = max(single_x_bytes, half_out_bytes)
        ping_buffer_bytes = max(single_x_bytes, half_out_bytes)
    else:
        pong_buffer_bytes = max(x_region_bytes, lds_out_bytes)
        ping_buffer_bytes = x_region_bytes

    def x_lds_elem():
        return default_f8_type()
    lds_pong_offset = 0
    lds_tid_offset_pong = _al(lds_pong_offset + pong_buffer_bytes, 4)
    pong_arena_bytes = lds_tid_offset_pong + lds_tid_bytes
    lds_ping_offset = 0
    ping_arena_bytes = lds_ping_offset + ping_buffer_bytes
    pong_field_bytes = _al(pong_arena_bytes, 128)
    ping_field_bytes = _al(ping_arena_bytes, 128)
    if waves_per_eu is not None and waves_per_eu >= 1:
        total_cu_lds = 160 * 1024
        min_lds = total_cu_lds // (waves_per_eu + 1) + 1
        cur_lds = pong_field_bytes + ping_field_bytes
        if cur_lds < min_lds:
            ping_field_bytes += min_lds - cur_lds
    kpack_bytes = 16
    out_elem_bytes = 4 if out_is_f32 else 2
    w_elem_bytes = 1
    w_elem_pack = 2 if is_f4_b else 1
    w_nbytes = experts * (2 * inter_dim) * model_dim * w_elem_bytes // w_elem_pack
    shared_w_nbytes = 2 * inter_dim * model_dim
    bias_nbytes = experts * (2 * inter_dim) * 4
    e_vec_s1 = min(tile_n // 32, 8)
    if need_quant:
        e_vec_s1 = max(2, e_vec_s1)
    num_threads_per_quant_blk_s1 = 32 // e_vec_s1
    shuffle_dists_s1 = []
    sh_val = 1
    while sh_val < num_threads_per_quant_blk_s1:
        shuffle_dists_s1.append(sh_val)
        sh_val *= 2
    num_shuffle_steps_s1 = len(shuffle_dists_s1)
    pipe_m_repeat = tile_m // 16
    pipe_k_unroll = tile_k_bytes // 128
    pipe_k_unroll_packed = pipe_k_unroll // pack_K
    pipe_num_acc_n = n_per_wave // 16
    pipe_a_groups = []
    for mi in range(pipe_m_repeat):
        grp = []
        for k in range(pipe_k_unroll):
            grp.append((k, mi))
            if len(grp) == 2:
                pipe_a_groups.append(grp)
                grp = []
        if grp:
            pipe_a_groups.append(grp)
    pipe_b_loads = []
    for ku in range(pipe_k_unroll):
        for ni in range(pipe_num_acc_n):
            pipe_b_loads.append(('gate', ku, ni))
            if not mock_gate_only and (not gate_up_interleave):
                pipe_b_loads.append(('up', ku, ni))
    pipe_num_acc_n_packed = pipe_num_acc_n // pack_N
    pipe_all_mfma = []
    for ku128 in range(pipe_k_unroll_packed):
        for ni_packed in range(pipe_num_acc_n_packed):
            for ikxdl in range(pack_K):
                for inxdl in range(pack_N):
                    k_idx = ku128 * pack_K + ikxdl
                    ni_idx = ni_packed * pack_N + inxdl
                    pipe_all_mfma.append((k_idx, ni_idx, ikxdl, inxdl, ku128))
    pipe_mfma_per_phase = max(1, len(pipe_all_mfma) // 4)
    pipe_n_phases = len(pipe_all_mfma) // pipe_mfma_per_phase
    a_groups_per_phase = (len(pipe_a_groups) + pipe_n_phases - 1) // pipe_n_phases
    pipe_phases = []
    mfma_i = 0
    a_i = 0
    for _p in range(pipe_n_phases):
        a_reads = []
        for _ in range(a_groups_per_phase):
            if a_i < len(pipe_a_groups):
                a_reads.extend(pipe_a_groups[a_i])
                a_i += 1
        phase = {'mfma': pipe_all_mfma[mfma_i:mfma_i + pipe_mfma_per_phase], 'a_reads': a_reads, 'b_loads': [], 'has_scale': _p == 0}
        mfma_i += pipe_mfma_per_phase
        pipe_phases.append(phase)
    bi = 0
    for _p in range(1, pipe_n_phases):
        rem_b = len(pipe_b_loads) - bi
        rem_p = pipe_n_phases - _p
        n_b = (rem_b + rem_p - 1) // rem_p if rem_p > 0 else 0
        for _ in range(n_b):
            if bi < len(pipe_b_loads):
                pipe_phases[_p]['b_loads'].append(pipe_b_loads[bi])
                bi += 1
    pp_mfma = [p['mfma'] for p in pipe_phases]
    pp_a_reads = [p['a_reads'] for p in pipe_phases]
    pp_b_loads = [p['b_loads'] for p in pipe_phases]
    pp_has_scale = [p['has_scale'] for p in pipe_phases]
    fp4_ratio = 2 if a_dtype == 'fp4' else 1
    gui_ratio = 1 if gate_up_interleave else 2
    if True:

        def _emit_moe_gemm1(arg_out: fx.Pointer, arg_x: fx.Pointer, arg_w: fx.Pointer, arg_scale_x: fx.Pointer, arg_scale_w: fx.Pointer, arg_shared_w: fx.Pointer, arg_shared_scale_w: fx.Pointer, arg_sorted_token_ids: fx.Pointer, arg_expert_ids: fx.Pointer, arg_sorted_weights: fx.Pointer, arg_num_valid_ids: fx.Pointer, arg_bias: fx.Pointer, arg_out_scale_sorted: fx.Pointer, i32_tokens_in: fx.Int32, i32_n_in: fx.Int32, i32_k_in: fx.Int32, i32_size_expert_ids_in: fx.Int32, f32_situ_beta: fx.Float32, f32_situ_beta_rcp: fx.Float32, f32_situ_linear_beta: fx.Float32, f32_situ_linear_beta_rcp: fx.Float32, f32_swiglu_limit: fx.Float32):
            tokens_in = fx.Index(i32_tokens_in)
            n_in = fx.Index(i32_n_in)
            k_in = fx.Index(i32_k_in)
            size_expert_ids_in = fx.Index(i32_size_expert_ids_in)
            swiglu_neg_limit = -f32_swiglu_limit
            x_elem = default_f8_type()
            f32 = _mixed_moe_gemm_2stage_common__T.f32
            i32 = _mixed_moe_gemm_2stage_common__T.i32
            i64 = _mixed_moe_gemm_2stage_common__T.i64
            f32_t = fx.Numeric.from_ir_type(f32)
            i32_t = fx.Numeric.from_ir_type(i32)
            i64_t = fx.Numeric.from_ir_type(i64)
            vec4_f32 = _mixed_moe_gemm_2stage_common__T.vec(4, f32)
            vec16_elems = 16 if a_elem_bytes == 1 else 8
            acc_init = fx.full(4, 0.0, fx.Float32).ir_value()
            c_n_total = experts * (2 * inter_dim)
            b_layout = make_preshuffle_b_layout(c_n=c_n_total, c_k=k_in // b_byte_div, kpack_bytes=kpack_bytes, elem_bytes=b_elem_bytes)
            layout_b = b_layout.layout_b
            shared_c_n_total = 2 * inter_dim
            shared_b_layout = make_preshuffle_b_layout(c_n=shared_c_n_total, c_k=k_in, kpack_bytes=kpack_bytes, elem_bytes=1)
            shared_layout_b = shared_b_layout.layout_b
            sorted_m = size_expert_ids_in * sort_block_m
            layout_a_scale = make_preshuffle_scale_layout(c_mn=sorted_m, c_k=model_dim)
            layout_b_scale = make_preshuffle_scale_layout(c_mn=c_n_total, c_k=model_dim)
            eff_lds_stride = lds_stride
            eff_tile_k_bytes = tile_k_bytes
            if const_expr(use_async_copy and a_elem_vec_pack > 1):
                eff_lds_stride = lds_stride // a_elem_vec_pack
                eff_tile_k_bytes = tile_k_bytes // a_elem_vec_pack
            shape_lds = fx.make_shape(tile_m, eff_lds_stride)
            stride_lds = fx.make_stride(eff_lds_stride, 1)
            layout_lds = fx.make_layout(shape_lds, stride_lds)
            tx = gpu.thread_id('x')
            by = gpu.block_id('x')
            bx_persist = gpu.block_id('y')
            if const_expr(n_rotate and xcd_swizzle == 0):
                # block y computes N tile x xor (y mod n_tiles) (a permutation of the tiles): the XCD (x) keeps its
                # slot, consecutive blocks on it read different N slabs of their experts
                n_tiles_rot = inter_dim // tile_n if not (mock_gate_only or gate_up_interleave) else 2 * inter_dim // tile_n
                if const_expr(n_tiles_rot & (n_tiles_rot - 1) == 0):
                    by = fx.Index(fx.Int32(by) ^ (fx.Int32(bx_persist) & fx.Int32(n_tiles_rot - 1)))
                else:
                    by = fx.Index((fx.Int32(by) + fx.Int32(bx_persist)) % fx.Int32(n_tiles_rot))
            if const_expr(xcd_swizzle > 0):
                num_xcds = 8
                one = 1
                tile_n_idx = tile_n
                inter_pad_idx = 2 * inter_dim_pad
                if const_expr(mock_gate_only or gate_up_interleave):
                    grid_x = (n_in - inter_pad_idx + tile_n_idx - one) // tile_n_idx
                else:
                    two = 2
                    grid_x = (n_in - inter_pad_idx + two * tile_n_idx - one) // tile_n_idx // two
                persist_m_idx = persist_m
                grid_y = (size_expert_ids_in + persist_m_idx - one) // persist_m_idx
                linear_id = bx_persist * grid_x + by
                num_workgroups = grid_x * grid_y
                num_xcds_idx = num_xcds
                workgroups_per_xcd = num_workgroups // num_xcds_idx
                workgroup_id = linear_id % num_xcds_idx * workgroups_per_xcd + linear_id // num_xcds_idx
                group_m = xcd_swizzle
                workgroups_per_group = group_m * grid_x
                group_id = workgroup_id // workgroups_per_group
                first_m = group_id * group_m
                remaining_m = grid_y - first_m
                group_size_m = (fx.Index(remaining_m) < group_m).select(remaining_m, group_m)
                workgroup_in_group = workgroup_id % workgroups_per_group
                bx_persist = first_m + workgroup_in_group % group_size_m
                by = workgroup_in_group // group_size_m
            by_n = by * tile_n
            k_base_idx = 0
            if const_expr(is_splitk):
                bz = gpu.block_id('z')
                k_base_idx = bz * k_dim
            k_blocks16 = eff_tile_k_bytes // 16
            layout_tx_wave_lane = fx.make_layout((num_waves_total, 64), stride=(64, 1))
            layout_lane16 = fx.make_layout((4, 16), stride=(16, 1))
            lds_out_elem_type = fx.Float32 if need_quant else fx.BFloat16 if out_is_bf16 else fx.Float16

            @fx.struct
            class _MoeGemm1Smem:
                pong: fx.Array[fx.Uint8, pong_field_bytes, 16]
                ping: fx.Array[fx.Uint8, ping_field_bytes, 16]
            _lds = fx.SharedAllocator().allocate(_MoeGemm1Smem).peek()
            lds_x_pong = _lds.pong.ptr
            lds_x_ping = _lds.ping.ptr
            base_ptr_pong = lds_x_pong
            base_ptr_ping = lds_x_ping
            if _use_cshuffle_epilog:
                lds_out = fx.recast_iter(lds_out_elem_type, lds_x_pong)
                lds_out_B = fx.recast_iter(lds_out_elem_type, lds_x_ping) if split_lds_out else None
            else:
                lds_out = None
                lds_out_B = None
            lds_tid = fx.recast_iter(fx.Int32, lds_x_pong) + fx.Int64(lds_tid_offset_pong // 4)
            c_a_pack = int(a_elem_vec_pack)
            c_elem_bytes = int(a_elem_bytes)
            x_nbytes_idx = tokens_in * k_in * c_elem_bytes // c_a_pack
            x_nbytes_i32 = fx.Int32(x_nbytes_idx)
            x_rsrc = ptr_rsrc(arg_x, x_nbytes_i32)
            shared_w_rsrc = ptr_rsrc(arg_shared_w, shared_w_nbytes)
            numids_rsrc = ptr_rsrc(arg_num_valid_ids, fx.Int32(4))
            num_valid_i32 = _ns_buffer_ops.buffer_load(numids_rsrc, fx.Int32(0), vec_width=1, dtype=_mixed_moe_gemm_2stage_common__T.i32)
            sx_rsrc = 1
            sw_rsrc = 1
            if const_expr(not a_scale_one):
                c32 = 32
                kblk = k_in // c32
                scale_rows = (sorted_m + 31) // 32 * 32
                sx_nbytes_idx = scale_rows * kblk
                sx_nbytes_i32 = fx.Int32(sx_nbytes_idx)
                sx_rsrc = ptr_rsrc(arg_scale_x, sx_nbytes_i32)
            c32 = 32
            kblk_w = k_in // c32
            mn_w = experts * (2 * inter_dim)
            sw_nbytes_idx = mn_w * kblk_w
            sw_nbytes_i32 = fx.Int32(sw_nbytes_idx)
            sw_rsrc = ptr_rsrc(arg_scale_w, sw_nbytes_i32)
            shared_scale_rows = (2 * inter_dim + 255) // 256 * 256
            shared_scale_cols = (model_dim // 32 + 7) // 8 * 8
            shared_sw_nbytes_i32 = fx.Int32(shared_scale_rows * shared_scale_cols)
            shared_sw_rsrc = ptr_rsrc(arg_shared_scale_w, shared_sw_nbytes_i32)
            sorted_nbytes_idx = size_expert_ids_in * (sort_block_m * 4)
            sorted_nbytes_i32 = fx.Int32(sorted_nbytes_idx)
            sorted_rsrc = ptr_rsrc(arg_sorted_token_ids, sorted_nbytes_i32)
            sorted_w_rsrc = ptr_rsrc(arg_sorted_weights, sorted_nbytes_i32)
            eid_nbytes_idx = size_expert_ids_in * 4
            eid_nbytes_i32 = fx.Int32(eid_nbytes_idx)
            expert_rsrc = ptr_rsrc(arg_expert_ids, eid_nbytes_i32)
            bias_rsrc = ptr_rsrc(arg_bias, bias_nbytes) if enable_bias else None
            sorted_scale_cols = (inter_dim // 32 + 7) // 8 * 8
            sorted_scale_cols_i32 = fx.Int32(sorted_scale_cols)
            sorted_scale_rsrc = None
            if const_expr(need_sort):
                sort_rows_idx = size_expert_ids_in * sort_block_m
                sort_padded_rows = (sort_rows_idx + 255) // 256 * 256
                sort_padded_cols = (sorted_scale_cols + 7) // 8 * 8
                sort_scale_nbytes = fx.Int32(sort_padded_rows * sort_padded_cols)
                sorted_scale_rsrc = ptr_rsrc(arg_out_scale_sorted, sort_scale_nbytes)
            PERSIST_M = persist_m
            c_pm = fx.Index(PERSIST_M)
            _pst = {}

            def moe_gemm1_body(shared_b: bool=False):
                bx_m = _pst.get('bx_m')
                expert_idx = _pst.get('expert_idx')
                body_k_base_idx = k_base_idx
                body_lds_x_pong = lds_x_pong
                body_lds_x_ping = lds_x_ping
                body_b_has_full_operand = is_f8_b or shared_b
                body_b_load_mult = 2 if body_b_has_full_operand else 1
                body_vmcnt_before_barrier = tile_m // 32 // fp4_ratio + tile_n // 32 * gui_ratio * body_b_load_mult
                expert_off_idx = expert_idx * (2 * inter_dim)
                if const_expr(shared_b):
                    weight_expert_off_idx = fx.Index(0)
                    weight_scale_rsrc = shared_sw_rsrc
                else:
                    weight_expert_off_idx = expert_off_idx
                    weight_scale_rsrc = sw_rsrc

                def mixed_b_mfma(a128, b128, acc, opsel_a, a_scale_val, opsel_b, b_scale_val):
                    return rocdl.mfma_scale_f32_16x16x128_f8f6f4(vec4_f32, [a128, b128, acc, cbsz, 0 if shared_b else blgp, opsel_a, a_scale_val, opsel_b, b_scale_val])
                per_expert_w_bytes = w_nbytes // experts
                w_addr_i64 = fx.Int64(fx.ptrtoint(arg_w))
                expert_byte_off = fx.Int64(expert_idx * per_expert_w_bytes)
                w_rsrc_e = _ns_buffer_ops.create_buffer_resource_from_addr((w_addr_i64 + expert_byte_off).ir_value(), num_records_bytes=per_expert_w_bytes)
                x_load_bytes = 16
                num_x_loads = bytes_per_thread_x // x_load_bytes
                chunk_i32 = x_load_bytes // 4
                c_k_div4 = k_in // c_a_pack * int(a_elem_bytes) // 4
                tile_k_dwords = int(tile_k) * int(a_elem_bytes) // (4 * int(a_elem_vec_pack))
                layout_x_tile_div4 = fx.make_layout((tile_m, tile_k_dwords), stride=(tile_k_dwords, 1))
                c_chunk_i32 = chunk_i32
                if const_expr(k_wave > 1):
                    x_load_tid = tx % a_load_threads
                else:
                    x_load_tid = tx
                tx_i32_base = x_load_tid * c_chunk_i32
                topk_i32 = fx.Int32(topk)
                mask24 = fx.Int32(16777215)
                tokens_i32 = fx.Int32(tokens_in)

                def x_tile_chunk_coord_i32(i: int):
                    return tile_chunk_coord_i32(tx_i32_base=tx_i32_base, i=i, total_threads=a_load_threads, layout_tile_div4=layout_x_tile_div4, chunk_i32=chunk_i32)

                def load_x(idx_i32):
                    idx_elem = idx_i32 if a_elem_bytes == 1 else idx_i32 * 2
                    return buffer_copy_gmem16_dwordx4(_ns_buffer_ops, elem_type=x_elem, idx_i32=idx_elem, rsrc=x_rsrc, vec_elems=vec16_elems)
                x_row_base_div4 = []
                x_col_local_i32 = []
                x_row_local = []
                for i in range_constexpr(num_x_loads):
                    row_local, col_local_i32 = x_tile_chunk_coord_i32(i)
                    x_row_local.append(row_local)
                    x_col_local_i32.append(col_local_i32)
                    sorted_row_i = bx_m + row_local
                    fused_i = _ns_buffer_ops.buffer_load(sorted_rsrc, sorted_row_i, vec_width=1, dtype=_mixed_moe_gemm_2stage_common__T.i32)
                    fused_u = fx.Uint32(fused_i)
                    t_i32 = fused_u & fx.Uint32(mask24)
                    s_i32 = fused_u >> 24
                    t_valid = t_i32 < fx.Uint32(tokens_i32)
                    s_valid = s_i32 < fx.Uint32(topk_i32)
                    ts_valid = t_valid & s_valid
                    t_safe = ts_valid.select(t_i32, fx.Uint32(0))
                    t_idx = fx.Index(t_safe)
                    x_row_base_div4.append(t_idx * c_k_div4)

                def load_x_tile(base_k):
                    base_k_div4 = base_k // c_a_pack * int(a_elem_bytes) // 4
                    parts = []
                    for i in range_constexpr(num_x_loads):
                        idx_i32 = x_row_base_div4[i] + base_k_div4 + x_col_local_i32[i]
                        x_vec = load_x(idx_i32)
                        parts.append(fx.Vector(x_vec).bitcast(i32_t))
                    return parts
                coord_wl = idx2crd(fx.Int32(tx), layout_tx_wave_lane)
                wave_id = coord_wl[0]
                lane_id = coord_wl[1]
                coord_l16 = idx2crd(fx.Int32(lane_id), layout_lane16)
                lane_div_16 = coord_l16[0]
                lane_mod_16 = coord_l16[1]
                row_a_lds = lane_mod_16
                col_offset_base = lane_div_16 * 16
                if const_expr(k_wave > 1):
                    wave_k_id = wave_id // num_n_waves
                    body_k_base_idx = body_k_base_idx + wave_k_id * klen
                    grp_x_bytes = wave_k_id * single_x_bytes
                    pong_off = lds_pong_offset + grp_x_bytes
                    ping_off = lds_ping_offset + grp_x_bytes
                    body_lds_x_pong = base_ptr_pong + fx.Int64(pong_off)
                    body_lds_x_ping = base_ptr_ping + fx.Int64(ping_off)
                else:
                    wave_k_id = 0
                num_acc_n = n_per_wave // 16
                c_n_per_wave = n_per_wave
                wave_n_id = wave_id % num_waves
                n_tile_base = wave_n_id * c_n_per_wave
                gate_n_intra_list = []
                gate_n_blk_list = []
                up_n_intra_list = []
                up_n_blk_list = []
                col_g_list = []
                c_n0_static = experts * (2 * inter_dim) // 16
                layout_n_blk_intra = fx.make_layout((c_n0_static, 16), stride=(16, 1))
                inter_idx = inter_dim
                for i in range_constexpr(num_acc_n):
                    offset = i * 16
                    c_offset = offset
                    if const_expr(not gate_up_interleave):
                        col_g = by_n + n_tile_base + c_offset + lane_mod_16
                        col_g_list.append(col_g)
                    global_n = by_n + n_tile_base + c_offset + lane_mod_16
                    gate_row_w = global_n
                    gate_coord = idx2crd(fx.Int32(gate_row_w), layout_n_blk_intra)
                    gate_n_blk_list.append(gate_coord[0])
                    gate_n_intra_list.append(gate_coord[1])
                    if const_expr(not mock_gate_only and (not gate_up_interleave)):
                        up_row_w = gate_row_w + inter_idx
                        up_coord = idx2crd(fx.Int32(up_row_w), layout_n_blk_intra)
                        up_n_blk_list.append(up_coord[0])
                        up_n_intra_list.append(up_coord[1])
                if const_expr(gate_up_interleave):
                    gui_num_acc_n_out = num_acc_n // pack_N
                    for gui_i in range_constexpr(gui_num_acc_n_out):
                        gui_offset = gui_i * 16
                        gui_c_offset = gui_offset
                        gui_col_g = (by_n + n_tile_base) // 2 + gui_c_offset + lane_mod_16
                        col_g_list.append(gui_col_g)
                m_repeat = tile_m // 16
                k_unroll = tile_k_bytes // 128
                k_unroll_packed = k_unroll // pack_K
                m_repeat_packed = m_repeat // pack_M
                num_acc_n_packed = num_acc_n // pack_N
                K_per_ku = tile_k // k_unroll
                pad_k_elems = model_dim_pad % tile_k if not is_splitk and model_dim_pad > 0 else 0
                pad_ku_skip = pad_k_elems // K_per_ku
                tail_ku = k_unroll - pad_ku_skip
                tail_ku_packed = (tail_ku + pack_K - 1) // pack_K if pad_ku_skip > 0 else None

                def load_b_packs_k64(base_k, ku: int, n_blk, n_intra):
                    c64 = 64
                    c1 = 1
                    k1 = lane_div_16
                    vec_elems = kpack_bytes // int(b_elem_bytes)

                    def load_cell(rsrc, b_layout_arg, elem_type, k0):
                        coord_pack = (fx.Int32(n_blk), fx.Int32(k0), fx.Int32(k1), fx.Int32(n_intra), 0)
                        idx_pack = _layout_utils__crd2idx(coord_pack, b_layout_arg)
                        b16 = _buffer_load_vec(_ns_buffer_ops, rsrc, idx_pack, elem_type=elem_type, vec_elems=vec_elems, elem_bytes=b_elem_bytes, offset_in_bytes=b_elem_bytes == 1, cache_modifier=b_nt)
                        b_i64x2 = fx.Vector(b16).bitcast(i64_t)
                        return (b_i64x2[0], b_i64x2[1])
                    routed_k0_base = base_k // c64 + ku * b_cells_per_ku
                    if const_expr(shared_b):
                        shared_k0_base = base_k * b_byte_div // c64
                        shared_k0_base += ku * 2
                        s0, s1 = load_cell(shared_w_rsrc, shared_layout_b, default_f8_type(), shared_k0_base)
                        s2, s3 = load_cell(shared_w_rsrc, shared_layout_b, default_f8_type(), shared_k0_base + c1)
                        return (s0, s1, s2, s3)
                    b0, b1 = load_cell(w_rsrc_e, layout_b, w_elem_type(), routed_k0_base)
                    if const_expr(is_f8_b):
                        b2, b3 = load_cell(w_rsrc_e, layout_b, w_elem_type(), routed_k0_base + c1)
                        return (b0, b1, b2, b3)
                    return (b0, b1)

                def load_b_tile(base_k, ku_limit=k_unroll):
                    """Load B tiles -> (gate_b_tile, up_b_tile); up is None for
                    interleave/mock. Tile entry (packs0..3); packs2/3 fp8-B only."""
                    gate_b_tile = []
                    up_b_tile = [] if not mock_gate_only and (not gate_up_interleave) else None
                    for ku in range_constexpr(ku_limit):
                        g_packs0, g_packs1, g_packs2, g_packs3 = ([], [], [], [])
                        u_packs0, u_packs1, u_packs2, u_packs3 = ([], [], [], [])
                        for ni in range_constexpr(num_acc_n):
                            gb = load_b_packs_k64(base_k, ku, gate_n_blk_list[ni], gate_n_intra_list[ni])
                            g_packs0.append(gb[0])
                            g_packs1.append(gb[1])
                            if const_expr(body_b_has_full_operand):
                                g_packs2.append(gb[2])
                                g_packs3.append(gb[3])
                            if const_expr(not mock_gate_only and (not gate_up_interleave)):
                                ub = load_b_packs_k64(base_k, ku, up_n_blk_list[ni], up_n_intra_list[ni])
                                u_packs0.append(ub[0])
                                u_packs1.append(ub[1])
                                if const_expr(body_b_has_full_operand):
                                    u_packs2.append(ub[2])
                                    u_packs3.append(ub[3])
                        gate_b_tile.append((g_packs0, g_packs1, g_packs2, g_packs3))
                        if const_expr(not mock_gate_only and (not gate_up_interleave)):
                            up_b_tile.append((u_packs0, u_packs1, u_packs2, u_packs3))
                    return (gate_b_tile, up_b_tile)
                scale_lane_elem = lane_div_16 * layout_b_scale.stride_klane + lane_mod_16
                gate_scale_bases = []
                up_scale_bases = []
                for ni in range_constexpr(num_acc_n_packed):
                    col_base = by_n + n_tile_base + ni * 16 * pack_N
                    gate_mni = (weight_expert_off_idx + col_base) // 32
                    gate_scale_bases.append(gate_mni * layout_b_scale.stride_n0 + scale_lane_elem)
                    if const_expr(not mock_gate_only and (not gate_up_interleave)):
                        up_mni = (weight_expert_off_idx + inter_idx + col_base) // 32
                        up_scale_bases.append(up_mni * layout_b_scale.stride_n0 + scale_lane_elem)
                if const_expr(not a_scale_one):
                    a_scale_bases = []
                    for mi in range_constexpr(m_repeat_packed):
                        a_mni = mi + bx_m // scale_mn_pack // 16
                        a_scale_bases.append(a_mni * layout_a_scale.stride_n0 + scale_lane_elem)
                c16_idx = 16
                c2_idx = 2
                scale_mask_lo = fx.Int32(255)
                m_half_idx = fx.Int32(0)
                m_half_i32 = fx.Int32(0)
                scale_shift = fx.Int32(0)
                scale_shift_hi = fx.Int32(0)
                n_half_idx = fx.Int32(0)
                n_half_i32 = fx.Int32(0)
                bscale_shift = fx.Int32(0)
                bscale_shift_hi = fx.Int32(0)
                if const_expr(pack_M < scale_mn_pack):
                    m_half_idx = bx_m // c16_idx % c2_idx
                    m_half_i32 = fx.Int32(m_half_idx)
                    scale_shift = m_half_i32 * 8
                    scale_shift_hi = scale_shift + 16
                if const_expr(pack_N < scale_mn_pack):
                    n_half_idx = n_tile_base // c16_idx % c2_idx
                    n_half_i32 = fx.Int32(n_half_idx)
                    bscale_shift = n_half_i32 * 8
                    bscale_shift_hi = bscale_shift + 16

                def rearrange_a_scale(raw_i32):
                    """Rearrange scale bytes for pack_M=1: extract m_half's k0,k1 bytes."""
                    if const_expr(pack_M >= scale_mn_pack):
                        return raw_i32
                    u = fx.Uint32(raw_i32)
                    b_k0 = u >> scale_shift & scale_mask_lo
                    b_k1 = u >> scale_shift_hi & scale_mask_lo
                    return (b_k0 | b_k1 << fx.Uint32(8)).ir_value()

                def rearrange_b_scale(raw_i32):
                    """Rearrange scale bytes for pack_N=1: extract n_half's k0,k1 bytes."""
                    if const_expr(pack_N >= scale_mn_pack):
                        return raw_i32
                    u = fx.Uint32(raw_i32)
                    b_k0 = u >> bscale_shift & scale_mask_lo
                    b_k1 = u >> bscale_shift_hi & scale_mask_lo
                    return (b_k0 | b_k1 << fx.Uint32(8)).ir_value()
                if const_expr(a_scale_one):
                    as1_const = fx.Int32(2139062143)
                    as1_vec = fx.Vector.from_elements([as1_const], i32_t)

                def prefetch_ab_scale_tile(base_k, ku_packed_limit=k_unroll_packed):
                    a_scale_tile = []
                    gate_b_scale = []
                    up_b_scale = [] if not mock_gate_only and (not gate_up_interleave) else None
                    for ku in range_constexpr(ku_packed_limit):
                        k_off = (ku + base_k) * layout_b_scale.stride_k0
                        for mi in range_constexpr(m_repeat_packed):
                            if const_expr(a_scale_one):
                                a_scale_tile.append(as1_vec)
                            else:
                                s = _ns_buffer_ops.buffer_load(sx_rsrc, a_scale_bases[mi] + k_off, vec_width=1, dtype=_mixed_moe_gemm_2stage_common__T.i32, cache_modifier=0)
                                s = rearrange_a_scale(s)
                                a_scale_tile.append(fx.Vector.from_elements([s], i32_t))
                        for ni in range_constexpr(num_acc_n_packed):
                            gs = _ns_buffer_ops.buffer_load(weight_scale_rsrc, gate_scale_bases[ni] + k_off, vec_width=1, dtype=_mixed_moe_gemm_2stage_common__T.i32, cache_modifier=0)
                            gs = rearrange_b_scale(gs)
                            gate_b_scale.append(fx.Vector.from_elements([gs], i32_t))
                            if const_expr(not mock_gate_only and (not gate_up_interleave)):
                                us = _ns_buffer_ops.buffer_load(weight_scale_rsrc, up_scale_bases[ni] + k_off, vec_width=1, dtype=_mixed_moe_gemm_2stage_common__T.i32, cache_modifier=0)
                                us = rearrange_b_scale(us)
                                up_b_scale.append(fx.Vector.from_elements([us], i32_t))
                    return [a_scale_tile, gate_b_scale, up_b_scale]
                lds_base_zero = 0

                def store_x_tile_to_lds(vec_x_in_parts, lds_buffer):
                    for i in range_constexpr(num_x_loads):
                        row_local = x_row_local[i]
                        col_local_i32 = x_col_local_i32[i]
                        if const_expr(x_load_bytes == 16):
                            lds_store_16b_xor16(lds_ptr=lds_buffer, layout_lds=layout_lds, row_local=row_local, col_local_i32=col_local_i32, tx_c4=4, k_blocks16=k_blocks16, lds_base=lds_base_zero, vec_part_i32x4=vec_x_in_parts[i], elem_bytes=elem_bytes)
                if const_expr(use_async_copy):
                    dma_bytes = 16
                    wave_size = 64
                    eff_bytes_per_buffer = int(tile_m) * int(eff_lds_stride) * int(a_elem_bytes)
                    num_dma_loads = max(1, eff_bytes_per_buffer // (a_load_threads * dma_bytes))

                    def dma_x_tile_to_lds(base_k, lds_buffer):
                        c4_idx = 4
                        base_k_div4 = base_k // c_a_pack * int(elem_bytes) // 4
                        lds_ptr_i64 = None
                        for i in range_constexpr(num_dma_loads):
                            row_local_i = x_row_local[i]
                            col_local_i32_i = x_col_local_i32[i]
                            col_local_sw = swizzle_xor16(row_local_i, col_local_i32_i * c4_idx, k_blocks16)
                            row_k_dw = x_row_base_div4[i] + base_k_div4
                            global_byte_idx = row_k_dw * c4_idx + col_local_sw
                            global_offset = fx.Int32(global_byte_idx)
                            if const_expr(i == 0):
                                lds_addr = fx.ptrtoint(lds_buffer) + wave_n_id * (wave_size * dma_bytes)
                                lds_ptr_i64 = rocdl.readfirstlane(_mixed_moe_gemm_2stage_common__T.i64, fx.Int64(lds_addr))
                            else:
                                lds_ptr_i64 = lds_ptr_i64 + fx.Int64(a_load_threads * dma_bytes)
                            lds_ptr = fx.to_llvm_ptr(fx.inttoptr(fx.PointerType.get(_mixed_moe_gemm_2stage_common__T.i8, fx.AddressSpace.Shared), lds_ptr_i64))
                            rocdl.raw_ptr_buffer_load_lds(x_rsrc, lds_ptr, fx.Int32(dma_bytes), global_offset, fx.Int32(0), fx.Int32(0), fx.Int32(0))

                    def prefetch_x_to_lds(base_k, lds_buffer):
                        dma_x_tile_to_lds(base_k, lds_buffer)

                def lds_load_packs_k64(curr_row_a_lds, col_base, lds_buffer):
                    col_base_swz_bytes = swizzle_xor16(curr_row_a_lds, col_base, k_blocks16)
                    col_base_swz = col_base_swz_bytes if elem_bytes == 1 else col_base_swz_bytes // 2
                    idx_a16 = _layout_utils__crd2idx([fx.Int32(curr_row_a_lds), fx.Int32(col_base_swz)], layout_lds)
                    loaded_u8 = fx.ptr_load(fx.recast_iter(fx.Uint8, lds_buffer) + fx.Int64(idx_a16), result_type=fx.Vector.make_type(16, fx.Uint8))
                    a_i64x2 = fx.Vector(loaded_u8).bitcast(fx.Int64)
                    a0 = a_i64x2[0]
                    a1 = a_i64x2[1]
                    return (a0, a1)

                def prefetch_full_a_from_lds(lds_buffer, ku_limit=k_unroll):
                    """Load entire A tile from LDS into registers before compute."""
                    a_regs = []
                    for k_idx in range_constexpr(ku_limit):
                        col_base = col_offset_base + k_idx * 128 // a_elem_vec_pack
                        for mi_idx in range_constexpr(m_repeat):
                            mi_val = mi_idx * 16
                            curr_row = row_a_lds + mi_val
                            a0, a1 = lds_load_packs_k64(curr_row, col_base, lds_buffer)
                            if const_expr(is_f8_a):
                                a2, a3 = lds_load_packs_k64(curr_row, col_base + 64, lds_buffer)
                                a_regs.append((a0, a1, a2, a3))
                            else:
                                a_regs.append((a0, a1))
                    return a_regs

                def compute_tile(acc_gate_in, acc_up_in, gate_b_tile_in, up_b_tile_in, a_tile_regs, a_scale=None, gate_b_scale=None, up_b_scale=None, *, prefetch_epilogue=False, ku_count=k_unroll):
                    gate_list = list(acc_gate_in)
                    single_b = mock_gate_only or gate_up_interleave
                    up_list = None if single_b else list(acc_up_in)
                    epilogue_pf = None
                    bias_pf = None
                    if const_expr(prefetch_epilogue):
                        if const_expr(enable_bias):
                            if const_expr(gate_up_interleave):
                                bias_pf = []
                                for ni in range_constexpr(num_acc_n):
                                    logical_col = (by_n + n_tile_base) // 2 + ni // 2 * 16 + lane_mod_16
                                    up_off = inter_idx if ni % 2 == 1 else 0
                                    bias_offset = expert_off_idx + up_off + logical_col
                                    bias_pf.append(load_bias_scalar(bias_rsrc, bias_offset))
                            else:
                                gate_bias_pf = []
                                up_bias_pf = [] if const_expr(not mock_gate_only) else None
                                for ni in range_constexpr(num_acc_n):
                                    global_n = by_n + n_tile_base + ni * 16 + lane_mod_16
                                    gate_bias_pf.append(load_bias_scalar(bias_rsrc, expert_off_idx + global_n))
                                    if const_expr(not mock_gate_only):
                                        up_bias_pf.append(load_bias_scalar(bias_rsrc, expert_off_idx + inter_idx + global_n))
                                bias_pf = (gate_bias_pf, up_bias_pf)
                        tw_pf = None
                        if const_expr(doweight_stage1):
                            tw_pf = []
                            lane_div_16_mul4_pf = lane_div_16 * 4
                            ii_idx_list_pf = list(range(4))
                            for mi in range_constexpr(m_repeat):
                                mi_base_pf = mi * 16
                                for ii in range_constexpr(4):
                                    row_off_pf = lane_div_16_mul4_pf + ii_idx_list_pf[ii]
                                    sorted_row_pf = bx_m + mi_base_pf + row_off_pf
                                    tw_pf.append(_ns_buffer_ops.buffer_load(sorted_w_rsrc, sorted_row_pf, vec_width=1, dtype=f32))
                        epilogue_pf = (None, tw_pf, bias_pf)
                    c0_i64 = fx.Int64(0)

                    def pack_i64x4_to_i32x8(x0, x1, x2, x3):
                        v4 = fx.Vector.from_elements([x0, x1, x2, x3], i64_t)
                        return v4.bitcast(i32_t)
                    eff_packed = (ku_count + pack_K - 1) // pack_K
                    for ku128 in range_constexpr(eff_packed):
                        for ni in range_constexpr(num_acc_n_packed):
                            gate_bs_i32 = gate_b_scale[ku128 * num_acc_n_packed + ni]
                            gate_bs_val = fx.Vector(gate_bs_i32)[0]
                            if const_expr(not single_b):
                                up_bs_i32 = up_b_scale[ku128 * num_acc_n_packed + ni]
                                up_bs_val = fx.Vector(up_bs_i32)[0]
                            for ikxdl in range_constexpr(pack_K):
                                k_idx = ku128 * pack_K + ikxdl
                                if const_expr(k_idx < ku_count):
                                    gate_bp = gate_b_tile_in[k_idx]
                                    if const_expr(not single_b):
                                        up_bp = up_b_tile_in[k_idx]
                                    for inxdl in range_constexpr(pack_N):
                                        ni_idx = ni * pack_N + inxdl
                                        if const_expr(body_b_has_full_operand):
                                            gb128 = pack_i64x4_to_i32x8(gate_bp[0][ni_idx], gate_bp[1][ni_idx], gate_bp[2][ni_idx], gate_bp[3][ni_idx])
                                        else:
                                            gb128 = pack_i64x4_to_i32x8(gate_bp[0][ni_idx], gate_bp[1][ni_idx], c0_i64, c0_i64)
                                        if const_expr(not single_b):
                                            if const_expr(body_b_has_full_operand):
                                                ub128 = pack_i64x4_to_i32x8(up_bp[0][ni_idx], up_bp[1][ni_idx], up_bp[2][ni_idx], up_bp[3][ni_idx])
                                            else:
                                                ub128 = pack_i64x4_to_i32x8(up_bp[0][ni_idx], up_bp[1][ni_idx], c0_i64, c0_i64)
                                        for mi in range_constexpr(m_repeat_packed):
                                            a_scale_i32 = a_scale[ku128 * m_repeat_packed + mi]
                                            a_scale_val = fx.Vector(a_scale_i32)[0]
                                            for imxdl in range_constexpr(pack_M):
                                                mi_idx = mi * pack_M + imxdl
                                                a_reg_idx = k_idx * m_repeat + mi_idx
                                                if const_expr(is_f8_a):
                                                    a0, a1, a2, a3 = a_tile_regs[a_reg_idx]
                                                    a128 = pack_i64x4_to_i32x8(a0, a1, a2, a3)
                                                else:
                                                    a0, a1 = a_tile_regs[a_reg_idx]
                                                    a128 = pack_i64x4_to_i32x8(a0, a1, c0_i64, c0_i64)
                                                acc_idx = mi_idx * num_acc_n + ni_idx
                                                gate_list[acc_idx] = mixed_b_mfma(a128, gb128, gate_list[acc_idx], ikxdl * pack_M + imxdl, a_scale_val, ikxdl * pack_N + inxdl, gate_bs_val)
                                                if const_expr(not single_b):
                                                    up_list[acc_idx] = mixed_b_mfma(a128, ub128, up_list[acc_idx], ikxdl * pack_M + imxdl, a_scale_val, ikxdl * pack_N + inxdl, up_bs_val)
                    return (gate_list, up_list, epilogue_pf)

                def load_a_subtile(k_idx, mi_idx, lds_buffer):
                    """Load a single A sub-tile from LDS (one ds_read)."""
                    col_base = col_offset_base + k_idx * 128 // a_elem_vec_pack
                    mi_val = mi_idx * 16
                    curr_row = row_a_lds + mi_val
                    a0, a1 = lds_load_packs_k64(curr_row, col_base, lds_buffer)
                    if const_expr(is_f8_a):
                        a2, a3 = lds_load_packs_k64(curr_row, col_base + 64, lds_buffer)
                        return (a0, a1, a2, a3)
                    else:
                        return (a0, a1)
                single_b_pipe = mock_gate_only or gate_up_interleave

                def compute_bmajor_mfma_phase(all_a_tiles, gate_b_single, up_b_single, a_scale_vals, gate_bs_val, up_bs_val, gate_list, up_list, k_idx, ni_idx, ikxdl, inxdl):
                    """B-major MFMA: fix one B (ni), cycle all A tiles (mi).

                    Packs B once and reuses across all mi iterations.
                    A tiles come from LDS (already available, no VMEM wait).

                    all_a_tiles: flat list indexed by [k*m_repeat + mi].
                    gate_b_single/up_b_single: (b0,b1) fp4 or (b0,b1,b2,b3) fp8 for
                      one ni; up is None under _single_b_pipe.
                    a_scale_vals: list of A scale scalars indexed by mi_packed.
                    """
                    c0_i64 = fx.Int64(0)

                    def pack(x0, x1, x2, x3):
                        v4 = fx.Vector.from_elements([x0, x1, x2, x3], i64_t)
                        return v4.bitcast(i32_t)

                    def pack_b(b_single):
                        if const_expr(body_b_has_full_operand):
                            return pack(b_single[0], b_single[1], b_single[2], b_single[3])
                        return pack(b_single[0], b_single[1], c0_i64, c0_i64)
                    gb128 = pack_b(gate_b_single)
                    if const_expr(not single_b_pipe):
                        ub128 = pack_b(up_b_single)
                    for mi_p in range_constexpr(m_repeat_packed):
                        a_scale_val = a_scale_vals[mi_p]
                        for imxdl in range_constexpr(pack_M):
                            mi_idx = mi_p * pack_M + imxdl
                            a_reg = all_a_tiles[k_idx * m_repeat + mi_idx]
                            if const_expr(is_f8_a):
                                a128 = pack(a_reg[0], a_reg[1], a_reg[2], a_reg[3])
                            else:
                                a128 = pack(a_reg[0], a_reg[1], c0_i64, c0_i64)
                            acc_idx = mi_idx * num_acc_n + ni_idx
                            gate_list[acc_idx] = mixed_b_mfma(a128, gb128, gate_list[acc_idx], ikxdl * pack_M + imxdl, a_scale_val, ikxdl * pack_N + inxdl, gate_bs_val)
                            if const_expr(not single_b_pipe):
                                up_list[acc_idx] = mixed_b_mfma(a128, ub128, up_list[acc_idx], ikxdl * pack_M + imxdl, a_scale_val, ikxdl * pack_N + inxdl, up_bs_val)

                def interleaved_half(lds_read, lds_write, next_k_dma_py, next_k_load, prev_a_tile, prev_gate_w, prev_up_w, prev_a_scale, prev_gate_bs, prev_up_bs, acc_gate, acc_up):
                    """One flatmm-style interleaved half-iteration (deep pipeline).

                    Generalized for arbitrary m_repeat (block_m=32, 64, ...).
                    DMA targets lds_write (OTHER buffer) while ds_read uses
                    lds_read (already DMA'd in previous half).

                    Interleaving schedule (per half):
                      Phase 0: scale VMEM + 2 ds_read(A) -> 4 MFMA(prev)
                      Phase 1..N: B VMEM(distributed) + 2 ds_read(A, if avail) -> 4 MFMA(prev)
                      Phase N+1..: remaining B VMEM -> 4 MFMA(prev)
                    """
                    abs_k = body_k_base_idx + next_k_load
                    bk = abs_k // b_byte_div
                    sk = abs_k // (pack_K * 128)
                    k_off = sk * layout_b_scale.stride_k0
                    rocdl.sched_barrier(0)
                    if const_expr(heterogeneous_b and use_async_copy):
                        barrier(vmcnt=0)
                    else:
                        rocdl.s_waitcnt(body_vmcnt_before_barrier)
                        barrier()
                    rocdl.sched_barrier(0)
                    abs_k_dma = body_k_base_idx + next_k_dma_py
                    if const_expr(use_async_copy and next_k_dma_py < int(k_dim)):
                        prefetch_x_to_lds(abs_k_dma, lds_write)
                    if const_expr(not use_async_copy):
                        x_regs = load_x_tile(abs_k_dma)
                    prev_asvs = []
                    for i_as in range_constexpr(len(prev_a_scale)):
                        prev_asvs.append(fx.Vector(prev_a_scale[i_as])[0])
                    prev_gsv_list = []
                    for i_gs in range_constexpr(len(prev_gate_bs)):
                        prev_gsv_list.append(fx.Vector(prev_gate_bs[i_gs])[0])
                    if const_expr(not single_b_pipe):
                        prev_usv_list = []
                        for i_us in range_constexpr(len(prev_up_bs)):
                            prev_usv_list.append(fx.Vector(prev_up_bs[i_us])[0])
                    a_all = {}
                    b_gate_all = {}
                    b_up_all = {}
                    for _p in range_constexpr(pipe_n_phases):
                        if const_expr(pp_has_scale[_p]):
                            new_as_list = []
                            new_gs_list = []
                            new_us_list = [] if const_expr(not single_b_pipe) else None
                            for ku_s in range_constexpr(k_unroll_packed):
                                ku_off = k_off + ku_s * layout_b_scale.stride_k0
                                for mi_p in range_constexpr(m_repeat_packed):
                                    if const_expr(a_scale_one):
                                        new_as_list.append(as1_const)
                                    else:
                                        raw_as = _ns_buffer_ops.buffer_load(sx_rsrc, a_scale_bases[mi_p] + ku_off, vec_width=1, dtype=_mixed_moe_gemm_2stage_common__T.i32, cache_modifier=0)
                                        new_as_list.append(rearrange_a_scale(raw_as))
                                for gs_ni in range_constexpr(num_acc_n_packed):
                                    gs_raw = _ns_buffer_ops.buffer_load(weight_scale_rsrc, gate_scale_bases[gs_ni] + ku_off, vec_width=1, dtype=_mixed_moe_gemm_2stage_common__T.i32, cache_modifier=0)
                                    new_gs_list.append(rearrange_b_scale(gs_raw))
                                if const_expr(not single_b_pipe):
                                    for us_ni in range_constexpr(num_acc_n_packed):
                                        us_raw = _ns_buffer_ops.buffer_load(weight_scale_rsrc, up_scale_bases[us_ni] + ku_off, vec_width=1, dtype=_mixed_moe_gemm_2stage_common__T.i32, cache_modifier=0)
                                        new_us_list.append(rearrange_b_scale(us_raw))
                        for b_j in range_constexpr(len(pp_b_loads[_p])):
                            b_type, b_ku, b_ni = pp_b_loads[_p][b_j]
                            if const_expr(b_type == 'gate'):
                                b_gate_all[b_ku, b_ni] = load_b_packs_k64(bk, b_ku, gate_n_blk_list[b_ni], gate_n_intra_list[b_ni])
                            else:
                                b_up_all[b_ku, b_ni] = load_b_packs_k64(bk, b_ku, up_n_blk_list[b_ni], up_n_intra_list[b_ni])
                        rocdl.sched_barrier(0)
                        for a_j in range_constexpr(len(pp_a_reads[_p])):
                            ak, ami = pp_a_reads[_p][a_j]
                            a_all[ak, ami] = load_a_subtile(ak, ami, lds_read)
                        rocdl.sched_barrier(0)
                        rocdl.s_setprio(1)
                        for m_j in range_constexpr(len(pp_mfma[_p])):
                            k_idx, ni_idx, ikxdl, inxdl, ku128 = pp_mfma[_p][m_j]
                            ni_packed_idx = ni_idx // pack_N

                            def mk_single(tile_entry, ni):
                                if const_expr(body_b_has_full_operand):
                                    return (tile_entry[0][ni], tile_entry[1][ni], tile_entry[2][ni], tile_entry[3][ni])
                                return (tile_entry[0][ni], tile_entry[1][ni])
                            up_b_single = mk_single(prev_up_w[k_idx], ni_idx) if not single_b_pipe else None
                            as_off = ku128 * m_repeat_packed
                            bs_idx = ku128 * num_acc_n_packed + ni_packed_idx
                            compute_bmajor_mfma_phase(prev_a_tile, mk_single(prev_gate_w[k_idx], ni_idx), up_b_single, prev_asvs[as_off:as_off + m_repeat_packed], prev_gsv_list[bs_idx], prev_usv_list[bs_idx] if not single_b_pipe else None, acc_gate, acc_up, k_idx, ni_idx, ikxdl, inxdl)
                        rocdl.s_setprio(0)
                        rocdl.sched_barrier(0)
                    cur_a_tile = []
                    for k in range_constexpr(k_unroll):
                        for mi in range_constexpr(m_repeat):
                            cur_a_tile.append(a_all[k, mi])
                    cur_gate_w = []
                    cur_up_w = None if single_b_pipe else []
                    for ku in range_constexpr(k_unroll):
                        g_packs0, g_packs1, g_packs2, g_packs3 = ([], [], [], [])
                        u_packs0, u_packs1, u_packs2, u_packs3 = ([], [], [], [])
                        for ni in range_constexpr(num_acc_n):
                            g = b_gate_all[ku, ni]
                            g_packs0.append(g[0])
                            g_packs1.append(g[1])
                            if const_expr(body_b_has_full_operand):
                                g_packs2.append(g[2])
                                g_packs3.append(g[3])
                            if const_expr(not single_b_pipe):
                                u = b_up_all[ku, ni]
                                u_packs0.append(u[0])
                                u_packs1.append(u[1])
                                if const_expr(body_b_has_full_operand):
                                    u_packs2.append(u[2])
                                    u_packs3.append(u[3])
                        cur_gate_w.append((g_packs0, g_packs1, g_packs2, g_packs3))
                        if const_expr(not single_b_pipe):
                            cur_up_w.append((u_packs0, u_packs1, u_packs2, u_packs3))
                    cur_a_scale = []
                    for i_as in range_constexpr(len(new_as_list)):
                        cur_a_scale.append(fx.Vector.from_elements([new_as_list[i_as]], i32_t))
                    cur_gate_bs = []
                    for i_gs in range_constexpr(len(new_gs_list)):
                        cur_gate_bs.append(fx.Vector.from_elements([new_gs_list[i_gs]], i32_t))
                    if const_expr(not single_b_pipe):
                        cur_up_bs = []
                        for i_us in range_constexpr(len(new_us_list)):
                            cur_up_bs.append(fx.Vector.from_elements([new_us_list[i_us]], i32_t))
                    else:
                        cur_up_bs = None
                    if const_expr(not use_async_copy):
                        store_x_tile_to_lds(x_regs, lds_write)
                    return (cur_a_tile, cur_gate_w, cur_up_w, cur_a_scale, cur_gate_bs, cur_up_bs, acc_gate, acc_up)
                rocdl.sched_barrier(0)
                k0 = body_k_base_idx
                if const_expr(use_async_copy):
                    prefetch_x_to_lds(k0, body_lds_x_pong)
                else:
                    x_regs0 = load_x_tile(k0)
                    store_x_tile_to_lds(x_regs0, body_lds_x_pong)
                rocdl.sched_barrier(0)
                k0_scale = body_k_base_idx // (pack_K * 128)
                a_scale_pong, gate_bs_pong, up_bs_pong = prefetch_ab_scale_tile(k0_scale)
                c_tile_m_idx = tile_m
                tid_in_range = fx.Index(tx) < c_tile_m_idx

                def _tid_then():
                    tid_row = bx_m + tx
                    tid_val = _ns_buffer_ops.buffer_load(sorted_rsrc, tid_row, vec_width=1, dtype=_mixed_moe_gemm_2stage_common__T.i32)
                    fx.ptr_store(fx.Vector.from_elements([tid_val], fx.Int32), lds_tid + fx.Int32(tx))

                @flyc.jit
                def _tid_dispatch():
                    if tid_in_range:
                        _tid_then()
                _tid_dispatch()
                acc_gate = [acc_init] * num_acc_n * m_repeat
                acc_up = [acc_init] * num_acc_n * m_repeat if not single_b_pipe else None
                k1 = body_k_base_idx + tile_k
                rocdl.sched_barrier(0)
                if const_expr(use_async_copy):
                    prefetch_x_to_lds(k1, body_lds_x_ping)
                else:
                    x_regs_prime = load_x_tile(k1)
                    store_x_tile_to_lds(x_regs_prime, body_lds_x_ping)
                k0_b = body_k_base_idx // b_byte_div
                gate_w0, up_w0 = load_b_tile(k0_b)
                if const_expr(use_async_copy):
                    rocdl.s_waitcnt(0)
                gpu.barrier()
                rocdl.sched_barrier(0)
                a_tile_pong = prefetch_full_a_from_lds(body_lds_x_pong)
                rocdl.sched_barrier(0)
                rocdl.s_waitcnt(6)
                num_k_tiles_py = int(klen) // int(tile_k)
                odd_k_tiles = num_k_tiles_py % 2 == 1
                tail_tiles = 1 if odd_k_tiles else 2
                k_main2_py = (num_k_tiles_py - tail_tiles) * int(tile_k)
                if const_expr(k_main2_py < 0):
                    k_main2_py = 0
                gate_w_pong = gate_w0
                up_w_pong = up_w0
                rocdl.sched_barrier(0)
                if const_expr(k_main2_py > 0):
                    for k_iv_py in range_constexpr(0, k_main2_py, tile_k * 2):
                        next_k_load_1 = k_iv_py + tile_k
                        next_k_load_2 = k_iv_py + tile_k * 2
                        next_k_dma_1 = k_iv_py + tile_k * 2
                        next_k_dma_2 = k_iv_py + tile_k * 3
                        a_tile_ping, gate_w_ping, up_w_ping, a_scale_ping, gate_bs_ping, up_bs_ping, acc_gate, acc_up = interleaved_half(body_lds_x_ping, body_lds_x_pong, next_k_dma_1, next_k_load_1, a_tile_pong, gate_w_pong, up_w_pong, a_scale_pong, gate_bs_pong, up_bs_pong, acc_gate, acc_up)
                        a_tile_pong, gate_w_pong, up_w_pong, a_scale_pong, gate_bs_pong, up_bs_pong, acc_gate, acc_up = interleaved_half(body_lds_x_pong, body_lds_x_ping, next_k_dma_2, next_k_load_2, a_tile_ping, gate_w_ping, up_w_ping, a_scale_ping, gate_bs_ping, up_bs_ping, acc_gate, acc_up)
                if const_expr(odd_k_tiles):
                    acc_gate, acc_up, epilogue_pf = compute_tile(acc_gate, acc_up, gate_w_pong, up_w_pong, a_tile_pong, a_scale_pong, gate_bs_pong, up_bs_pong, prefetch_epilogue=True, ku_count=tail_ku if pad_ku_skip > 0 else k_unroll)
                else:
                    k_tail_rel = klen - tile_k
                    k_tail1 = body_k_base_idx + k_tail_rel
                    x_regs_ping = []
                    if const_expr(use_async_copy):
                        prefetch_x_to_lds(k_tail1, body_lds_x_ping)
                    else:
                        x_regs_ping = load_x_tile(k_tail1)
                    if const_expr(pad_ku_skip > 0):
                        gate_w_ping, up_w_ping = load_b_tile(k_tail1 // b_byte_div, ku_limit=tail_ku)
                        a_scale_ping, gate_bs_ping, up_bs_ping = prefetch_ab_scale_tile(k_tail1 // (pack_K * 128), ku_packed_limit=tail_ku_packed)
                    else:
                        gate_w_ping, up_w_ping = load_b_tile(k_tail1 // b_byte_div)
                        a_scale_ping, gate_bs_ping, up_bs_ping = prefetch_ab_scale_tile(k_tail1 // (pack_K * 128))
                    acc_gate, acc_up, _ = compute_tile(acc_gate, acc_up, gate_w_pong, up_w_pong, a_tile_pong, a_scale_pong, gate_bs_pong, up_bs_pong)
                    if const_expr(not use_async_copy):
                        store_x_tile_to_lds(x_regs_ping, body_lds_x_ping)
                    rocdl.s_waitcnt(0)
                    barrier()
                    if const_expr(pad_ku_skip > 0):
                        a_tile_ping = prefetch_full_a_from_lds(body_lds_x_ping, ku_limit=tail_ku)
                    else:
                        a_tile_ping = prefetch_full_a_from_lds(body_lds_x_ping)
                    acc_gate, acc_up, epilogue_pf = compute_tile(acc_gate, acc_up, gate_w_ping, up_w_ping, a_tile_ping, a_scale_ping, gate_bs_ping, up_bs_ping, prefetch_epilogue=True, ku_count=tail_ku if pad_ku_skip > 0 else k_unroll)
                bias_pf = None
                if const_expr(epilogue_pf is not None):
                    _, _, bias_pf = epilogue_pf
                activation_params = SituParams(f32_situ_beta, f32_situ_beta_rcp, f32_situ_linear_beta, f32_situ_linear_beta_rcp, swiglu_neg_limit)

                def activate_pair(g, u):
                    if const_expr(act == 'silu'):
                        activation_neg_limit = fx.Float32(float('-inf')) if const_expr(shared_b and (not clamp_shared)) else swiglu_neg_limit
                        g, u = clamp_gate_up(g, u, activation_neg_limit)
                        return silu_mul_batch([g], [u])[0]
                    return gate_up_act(act, [g], [u], activation_params)[0]

                def act_vec4(gate_v4, up_v4):
                    """Dispatch activation based on `act` parameter."""
                    if const_expr(shared_b and need_fp8):
                        gate_v4 = gate_v4.to(fx.BFloat16).to(fx.Float32)
                        up_v4 = up_v4.to(fx.BFloat16).to(fx.Float32)
                    result = fx.Vector.from_elements([activate_pair(fx.Vector(gate_v4)[i], fx.Vector(up_v4)[i]) for i in range_constexpr(4)], f32_t)
                    if const_expr(shared_b and need_fp8):
                        result = result.to(fx.BFloat16).to(fx.Float32)
                    return result

                def act_elem(g, u):
                    """Scalar activation, byte-identical per-element to _act_vec4.
                    Used by the fused k-split epilogue (operates on summed f32
                    gate/up scalars in the CShuffle read phase)."""
                    if const_expr(shared_b and need_fp8):
                        g = g.to(fx.BFloat16).to(fx.Float32)
                        u = u.to(fx.BFloat16).to(fx.Float32)
                    result = activate_pair(g, u)
                    if const_expr(shared_b and need_fp8):
                        result = result.to(fx.BFloat16).to(fx.Float32)
                    return result
                kwave_fused = const_expr(k_wave > 1 and (not enable_bias) and (not is_splitk) and (not gate_up_interleave) and need_quant)
                if const_expr(k_wave > 1 and (not kwave_fused)):
                    has_up = const_expr(acc_up is not None)
                    nm = num_acc_n * m_repeat
                    grp_stride = 64 * nm
                    scr_g = fx.recast_iter(fx.Float32, base_ptr_pong)
                    if const_expr(has_up):
                        scr_u = fx.recast_iter(fx.Float32, base_ptr_ping)
                    c_gs = grp_stride
                    c4 = 4
                    c64 = 64
                    my_base = wave_id * c_gs + lane_id
                    gpu.barrier()
                    for ai in range_constexpr(nm):
                        sidx = (my_base + ai * c64) * c4
                        fx.ptr_store(fx.Vector(acc_gate[ai]), scr_g + fx.Int64(sidx))
                        if const_expr(has_up):
                            fx.ptr_store(fx.Vector(acc_up[ai]), scr_u + fx.Int64(sidx))
                    gpu.barrier()
                    for ai in range_constexpr(nm):
                        ai_off = ai * c64 + lane_id
                        gvs = []
                        uvs = []
                        for g in range_constexpr(k_wave):
                            peer = g * num_n_waves + wave_n_id
                            pidx = (peer * c_gs + ai_off) * c4
                            gvs.append(fx.ptr_load(scr_g + fx.Int64(pidx), result_type=vec4_f32).ir_value())
                            if const_expr(has_up):
                                uvs.append(fx.ptr_load(scr_u + fx.Int64(pidx), result_type=vec4_f32).ir_value())
                        sg = gvs[0]
                        for g in range_constexpr(1, k_wave):
                            sg = sg + gvs[g]
                        acc_gate[ai] = sg
                        if const_expr(has_up):
                            su = uvs[0]
                            for g in range_constexpr(1, k_wave):
                                su = su + uvs[g]
                            acc_up[ai] = su
                if const_expr(enable_bias and (not is_splitk)):
                    bias_up_vals = None
                    if const_expr(bias_pf is not None):
                        if const_expr(gate_up_interleave):
                            bias_gate_vals = bias_pf
                        else:
                            bias_gate_vals, bias_up_vals = bias_pf
                    else:
                        bias_gate_vals = []
                        for ni in range_constexpr(num_acc_n):
                            if const_expr(gate_up_interleave):
                                logical_col = (by_n + n_tile_base) // 2 + ni // 2 * 16 + lane_mod_16
                                up_off = inter_idx if ni % 2 == 1 else 0
                                bias_off = expert_off_idx + up_off + logical_col
                            else:
                                bn = by_n + n_tile_base + ni * 16 + lane_mod_16
                                bias_off = expert_off_idx + bn
                            bias_gate_vals.append(load_bias_scalar(bias_rsrc, bias_off))
                        if const_expr(not (mock_gate_only or gate_up_interleave)):
                            bias_up_vals = []
                            for ni in range_constexpr(num_acc_n):
                                bn = by_n + n_tile_base + ni * 16 + lane_mod_16
                                bias_up_vals.append(load_bias_scalar(bias_rsrc, expert_off_idx + inter_idx + bn))
                    for mi in range_constexpr(m_repeat):
                        for ni in range_constexpr(num_acc_n):
                            aidx = mi * num_acc_n + ni
                            bsplat = fx.Vector.from_elements([bias_gate_vals[ni]] * 4, f32_t)
                            acc_gate[aidx] = acc_gate[aidx] + bsplat
                    if const_expr(not (mock_gate_only or gate_up_interleave)):
                        for mi in range_constexpr(m_repeat):
                            for ni in range_constexpr(num_acc_n):
                                aidx = mi * num_acc_n + ni
                                bsplat = fx.Vector.from_elements([bias_up_vals[ni]] * 4, f32_t)
                                acc_up[aidx] = acc_up[aidx] + bsplat
                if const_expr(gate_up_interleave and (not is_splitk)):
                    gui_out_n = num_acc_n // pack_N
                    acc = [None] * (gui_out_n * m_repeat)
                    for mi in range_constexpr(m_repeat):
                        for ni in range_constexpr(gui_out_n):
                            g_idx = mi * num_acc_n + ni * pack_N
                            u_idx = g_idx + 1
                            out_idx = mi * gui_out_n + ni
                            acc[out_idx] = act_vec4(acc_gate[g_idx], acc_gate[u_idx])
                elif const_expr(not is_splitk and (not kwave_fused)):
                    acc = [None] * (int(num_acc_n) * int(m_repeat))
                    for mi in range_constexpr(m_repeat):
                        for ni in range_constexpr(num_acc_n):
                            aidx = mi * num_acc_n + ni
                            acc[aidx] = act_vec4(acc_gate[aidx], acc_up[aidx])
                tw_pf = None
                bias_pf = None
                if const_expr(epilogue_pf is not None):
                    _, tw_pf, bias_pf = epilogue_pf
                mask24_i32 = fx.Int32(16777215)
                topk_i32_v = topk_i32
                tokens_i32_v = tokens_i32
                out_base_i64 = fx.Int64(fx.ptrtoint(arg_out))
                out_base_idx = fx.Index(out_base_i64)
                if const_expr(lds_out is None):
                    raise RuntimeError('CShuffle epilogue requires lds_out')
                apply_weight = doweight_stage1 and (not is_splitk)

                def write_row_to_lds(*, mi: int, ii: int, row_in_tile, row, row_base_lds, col_base_local, num_acc_n: int, lds_out):
                    if const_expr(apply_weight):
                        tw_idx = mi * 4 + ii
                        if const_expr(tw_pf is not None):
                            tw = tw_pf[tw_idx]
                        else:
                            tw = _ns_buffer_ops.buffer_load(sorted_w_rsrc, row, vec_width=1, dtype=f32)
                    for ni in range_constexpr(num_acc_n):
                        col_local = col_base_local + ni * 16
                        acc_idx = mi * num_acc_n + ni
                        v = fx.Vector(acc[acc_idx])[ii]
                        if const_expr(apply_weight):
                            v = v * tw
                        if const_expr(need_quant):
                            lds_idx = row_base_lds + col_local
                            fx.ptr_store(fx.Vector.from_elements([v], fx.Float32), lds_out + fx.Int32(lds_idx))
                        else:
                            out_ty = fx.Numeric.from_ir_type(out_elem())
                            v_out = v.to(out_ty)
                            lds_idx = row_base_lds + col_local
                            out_fly_dtype = fx.BFloat16 if out_is_bf16 else fx.Float16
                            fx.ptr_store(fx.Vector.from_elements([v_out], out_fly_dtype), lds_out + fx.Int32(lds_idx))
                out_row_stride = inter_dim * 2 * out_elem_bytes if is_splitk else inter_dim // 2 if need_fp4 else inter_dim if need_fp8 else inter_dim * out_elem_bytes

                def precompute_row(*, row_local, row):
                    fused2 = fx.ptr_load(lds_tid + fx.Int32(row_local)).ir_value()
                    row_i32 = fx.Int32(row)
                    row_valid0 = fx.Uint32(row_i32) < fx.Uint32(num_valid_i32)
                    t = fused2 & mask24_i32
                    s = fused2 >> 24
                    t_ok = fx.Uint32(t) < fx.Uint32(tokens_i32_v)
                    s_ok = fx.Uint32(s) < fx.Uint32(topk_i32_v)
                    row_valid = row_valid0 & (t_ok & s_ok)
                    t_idx = fx.Index(t)
                    s_idx = fx.Index(s)
                    ts_idx = t_idx * topk + s_idx
                    if const_expr(v2_output_layout):
                        payload_row_idx = row
                    else:
                        payload_row_idx = ts_idx
                    row_byte_base = out_base_idx + payload_row_idx * out_row_stride
                    return ((fused2, row_byte_base), row_valid)
                e_vec = e_vec_s1
                e_vec_sk = 2
                cshuffle_nlane = min(32, tile_n // e_vec)
                cshuffle_nlane_sk = min(32, tile_n // e_vec_sk)
                c0_i32 = fx.Int32(0)
                c1_i32 = fx.Int32(1)
                c2_i32 = fx.Int32(2)
                c3_i32 = fx.Int32(3)
                c4_i32 = fx.Int32(4)
                c5_i32 = fx.Int32(5)
                c15_i32 = fx.Int32(15)
                c22_i32 = fx.Int32(22)
                c23_i32 = fx.Int32(23)
                c28_i32 = fx.Int32(28)
                c31_i32 = fx.Int32(31)
                c32_i32 = fx.Int32(32)
                c64_i32 = fx.Int32(64)
                c254_i32 = fx.Int32(254)
                c256_i32 = fx.Int32(256)
                c0xFF800000_i32 = fx.Int32(4286578688)
                c0x400000_i32 = fx.Int32(4194304)
                c0x7FFFFFFF_i32 = fx.Int32(2147483647)
                c0x80000000_i32 = fx.Int32(2147483648)
                c0x3F800000_i32 = fx.Int32(1065353216)
                c0x40C00000_i32 = fx.Int32(1086324736)
                c0x4A800000_i32 = fx.Int32(1249902592)
                c0xC11FFFFF_i32 = fx.Int32(3240099839)
                c0x7_i32 = fx.Int32(7)
                c0_f32 = fx.Float32(0.0)
                fp_headroom = 2 if need_fp4 else 8 if need_fp8 else 0
                c_headroom_i32 = fx.Int32(fp_headroom)

                def f32_to_e2m1(qx_f32):
                    """Convert a scaled f32 value to fp4 (e2m1) 4-bit integer."""
                    qx = qx_f32.bitcast(fx.Int32)
                    s = qx & c0x80000000_i32
                    qx_abs = qx & c0x7FFFFFFF_i32
                    denormal_mask = fx.Uint32(qx_abs) < fx.Uint32(c0x3F800000_i32)
                    normal_mask = (fx.Uint32(qx_abs) < fx.Uint32(c0x40C00000_i32)) & (fx.Uint32(qx_abs) >= fx.Uint32(c0x3F800000_i32))
                    denorm_f32 = qx_abs.bitcast(fx.Float32) + c0x4A800000_i32.bitcast(fx.Float32)
                    denormal_x = denorm_f32.bitcast(fx.Int32) - c0x4A800000_i32
                    mant_odd = qx_abs >> c22_i32 & c1_i32
                    normal_x = qx_abs + c0xC11FFFFF_i32 + mant_odd
                    normal_x = normal_x >> c22_i32
                    e2m1 = normal_mask.select(normal_x, c0x7_i32)
                    e2m1 = denormal_mask.select(denormal_x, e2m1)
                    return s >> c28_i32 | e2m1
                if const_expr(need_sort):
                    n32_sort = sorted_scale_cols_i32 * c32_i32
                sk_n_offset = [0]

                def store_pair(*, row_local, row, row_ctx, col_pair0, col_g0, frag):
                    _fused, row_byte_base = row_ctx
                    if const_expr(need_quant and (not is_splitk)):
                        frag_vals = []
                        for i in range_constexpr(e_vec):
                            frag_vals.append(fx.Vector(frag)[i])
                        local_max = c0_f32
                        for i in range_constexpr(e_vec):
                            abs_v = fx.math.absf(frag_vals[i])
                            local_max = fx.maximumf(local_max, abs_v)
                        for si in range_constexpr(num_shuffle_steps_s1):
                            off = fx.Int32(shuffle_dists_s1[si])
                            peer = local_max.shuffle_xor(off, c64_i32)
                            local_max = fx.maximumf(local_max, peer)
                        max_i32 = local_max.bitcast(fx.Uint32)
                        max_rounded = max_i32 + c0x400000_i32 & fx.Uint32(c0xFF800000_i32)
                        exp_field = max_rounded >> c23_i32
                        e8m0_biased = fx.max(fx.Int32(exp_field) - c_headroom_i32, c0_i32)
                        quant_exp = c254_i32 - e8m0_biased
                        quant_scale = (quant_exp << c23_i32).bitcast(fx.Float32)
                        if const_expr(need_fp4):
                            packed_i32 = c0_i32
                            native_scale = (e8m0_biased << c23_i32).bitcast(fx.Float32)
                            for k in range_constexpr(e_vec // 2):
                                src0 = frag_vals[2 * k]
                                src1 = frag_vals[2 * k + 1]
                                packed_i32 = rocdl.cvt_scalef32_pk_fp4_f32(_mixed_moe_gemm_2stage_common__T.i32, fx.as_ir_value(packed_i32), src0.ir_value(), src1.ir_value(), native_scale.ir_value(), k)
                            ptr_addr_idx = row_byte_base + col_g0 // 2
                            pack_bytes = e_vec // 2
                            if const_expr(pack_bytes == 1):
                                store_val = fx.Int8(packed_i32)
                                fx.generic_store(_idx_to_fly_ptr(ptr_addr_idx, store_val, 1), store_val, nontemporal=True)
                            elif const_expr(pack_bytes == 2):
                                store_val = fx.Int16(packed_i32)
                                fx.generic_store(_idx_to_fly_ptr(ptr_addr_idx, store_val, 2), store_val, nontemporal=True)
                            else:
                                packed_raw = packed_i32._value if hasattr(packed_i32, '_value') else packed_i32
                                fx.generic_store(_idx_to_fly_ptr(ptr_addr_idx, packed_raw, 4), packed_raw, nontemporal=True)
                        elif const_expr(need_fp8):
                            scaled_vals = []
                            for i in range_constexpr(e_vec):
                                scaled_vals.append(frag_vals[i] * quant_scale)
                            ptr_addr_idx = row_byte_base + col_g0
                            if const_expr(e_vec <= 4):
                                packed_i32 = c0_i32
                                for w in range_constexpr(e_vec // 2):
                                    packed_i32 = rocdl.cvt_pk_fp8_f32(_mixed_moe_gemm_2stage_common__T.i32, scaled_vals[2 * w], scaled_vals[2 * w + 1], packed_i32, w)
                                if const_expr(e_vec == 2):
                                    store_val = fx.Int16(packed_i32)
                                    fx.generic_store(_idx_to_fly_ptr(ptr_addr_idx, store_val, 2), store_val, nontemporal=True)
                                else:
                                    packed_raw = packed_i32._value if hasattr(packed_i32, '_value') else packed_i32
                                    fx.generic_store(_idx_to_fly_ptr(ptr_addr_idx, packed_raw, 4), packed_raw, nontemporal=True)
                            else:
                                for wg in range_constexpr(e_vec // 4):
                                    b = wg * 4
                                    packed_w = c0_i32
                                    packed_w = rocdl.cvt_pk_fp8_f32(_mixed_moe_gemm_2stage_common__T.i32, scaled_vals[b], scaled_vals[b + 1], packed_w, 0)
                                    packed_w = rocdl.cvt_pk_fp8_f32(_mixed_moe_gemm_2stage_common__T.i32, scaled_vals[b + 2], scaled_vals[b + 3], packed_w, 1)
                                    word_ptr = ptr_addr_idx + wg * 4
                                    packed_raw = packed_w._value if hasattr(packed_w, '_value') else packed_w
                                    fx.generic_store(_idx_to_fly_ptr(word_ptr, packed_raw, 4), packed_raw, nontemporal=True)
                        if const_expr(need_sort):
                            col_g0_i32 = fx.Int32(col_g0)
                            is_scale_writer = col_g0_i32 & c31_i32 == c0_i32

                            def _scale_writer_then():
                                row_i32_s = fx.Int32(row)
                                col_s_i32 = col_g0_i32 >> c5_i32
                                d0 = row_i32_s >> c5_i32
                                d1 = row_i32_s >> c4_i32 & c1_i32
                                d2 = row_i32_s & c15_i32
                                d3 = col_s_i32 >> c3_i32
                                d4 = col_s_i32 >> c2_i32 & c1_i32
                                d5 = col_s_i32 & c3_i32
                                byte_off = d0 * n32_sort + d3 * c256_i32 + d5 * c64_i32 + d2 * c4_i32 + d4 * c2_i32 + d1
                                e8m0_i8 = fx.Int8(e8m0_biased)
                                _ns_buffer_ops.buffer_store(e8m0_i8, sorted_scale_rsrc, byte_off, offset_is_bytes=True)

                            @flyc.jit
                            def _scale_writer_dispatch():
                                if is_scale_writer:
                                    _scale_writer_then()
                            _scale_writer_dispatch()
                    elif const_expr(is_splitk):
                        col_idx = col_g0 + sk_n_offset[0]
                        byte_off_col = col_idx * out_elem_bytes
                        ptr_addr_idx = row_byte_base + byte_off_col
                        frag_vec = fx.Vector(frag)
                        fx.atomic_add(_idx_to_fly_ptr(ptr_addr_idx, frag_vec, e_vec_sk * out_elem_bytes), frag_vec, syncscope='agent')
                    else:
                        col_idx = col_g0
                        byte_off_col = col_idx * out_elem_bytes
                        ptr_addr_idx = row_byte_base + byte_off_col
                        frag_v = frag._value if hasattr(frag, '_value') else frag
                        fx.generic_store(_idx_to_fly_ptr(ptr_addr_idx, frag_v, e_vec * out_elem_bytes), frag_v, nontemporal=True)
                frag_elem = _mixed_moe_gemm_2stage_common__T.f32 if need_quant else _mixed_moe_gemm_2stage_common__T.bf16 if out_is_bf16 else _mixed_moe_gemm_2stage_common__T.f16
                if const_expr(kwave_fused):
                    slab_n = tile_m * tile_n
                    gate_slab = fx.recast_iter(fx.Float32, base_ptr_pong)
                    up_slab = fx.recast_iter(fx.Float32, base_ptr_ping)
                    c_tn = tile_n
                    c_slabn = slab_n
                    kg_base = wave_k_id * c_slabn
                    vecev_f32 = _mixed_moe_gemm_2stage_common__T.vec(e_vec, f32)
                    gpu.barrier()

                    def fused_write(mi, ii, row_in_tile, row):
                        rb = row_in_tile * c_tn
                        for ni in range_constexpr(num_acc_n):
                            col = n_tile_base + lane_mod_16 + ni * 16
                            aidx = mi * num_acc_n + ni
                            gv = fx.Vector(acc_gate[aidx])[ii]
                            uv = fx.Vector(acc_up[aidx])[ii]
                            idx = kg_base + rb + col
                            fx.ptr_store(fx.Vector.from_elements([gv], fx.Float32), gate_slab + fx.Int32(idx))
                            fx.ptr_store(fx.Vector.from_elements([uv], fx.Float32), up_slab + fx.Int32(idx))
                    default_epilog(m_repeat=m_repeat, lane_div_16=lane_div_16, bx_m=bx_m, body_row=fused_write)
                    gpu.barrier()
                    cn = int(cshuffle_nlane)
                    cm = int(total_threads) // cn
                    mreps = int(tile_m) // cm
                    nreps = int(tile_n) // (cn * int(e_vec))
                    c_cn = cn
                    c_ev = e_vec
                    m_lane = tx // c_cn
                    n_lane = tx % c_cn
                    for mr in range_constexpr(mreps):
                        _row_local = mr * cm + m_lane
                        row = bx_m + _row_local
                        rc, rp = precompute_row(row_local=_row_local, row=row)

                        def fused_read(_row_local=_row_local, row=row, rc=rc):
                            rb = _row_local * c_tn
                            for nr in range_constexpr(nreps):
                                cp0 = nr * (cn * int(e_vec)) + n_lane * c_ev
                                base = rb + cp0
                                gsum = [None] * int(e_vec)
                                usum = [None] * int(e_vec)
                                for kg in range_constexpr(k_wave):
                                    ko = kg * c_slabn + base
                                    gvv = fx.ptr_load(gate_slab + fx.Int32(ko), result_type=vecev_f32).ir_value()
                                    uvv = fx.ptr_load(up_slab + fx.Int32(ko), result_type=vecev_f32).ir_value()
                                    for e in range_constexpr(int(e_vec)):
                                        ge = fx.Vector(gvv)[e]
                                        ue = fx.Vector(uvv)[e]
                                        if kg == 0:
                                            gsum[e] = ge
                                            usum[e] = ue
                                        else:
                                            gsum[e] = gsum[e] + ge
                                            usum[e] = usum[e] + ue
                                fe = [act_elem(gsum[e], usum[e]) for e in range_constexpr(int(e_vec))]
                                frag = fx.Vector.from_elements(fe, f32_t)
                                store_pair(row_local=_row_local, row=row, row_ctx=rc, col_pair0=cp0, col_g0=by_n + cp0, frag=frag)

                        @flyc.jit
                        def _fused_read_dispatch(fused_read=fused_read, rp=rp):
                            if rp:
                                fused_read()
                        _fused_read_dispatch()
                elif const_expr(gate_up_interleave and (not is_splitk)):
                    gui_eff_n = gui_out_n
                    gui_tile_n = tile_n // 2
                    gui_cshuffle_nlane = min(32, gui_tile_n // e_vec)
                    gui_by_n = by_n // 2
                    gui_n_tile_base = n_tile_base // 2
                    c_shuffle_epilog(tile_m=tile_m, tile_n=gui_tile_n, e_vec=e_vec, cshuffle_nlane=gui_cshuffle_nlane, block_size=total_threads, m_repeat=m_repeat, num_acc_n=gui_eff_n, tx=tx, lane_div_16=lane_div_16, lane_mod_16=lane_mod_16, bx_m=bx_m, by_n=gui_by_n, n_tile_base=gui_n_tile_base, lds_out=lds_out, frag_elem_type=frag_elem, write_row_to_lds=write_row_to_lds, precompute_row=precompute_row, store_pair=store_pair)
                elif const_expr(mock_gate_only or (gate_up_interleave and is_splitk)):
                    eff_e_vec = e_vec_sk
                    acc = acc_gate
                    c_shuffle_epilog(tile_m=tile_m, tile_n=tile_n, e_vec=eff_e_vec, cshuffle_nlane=cshuffle_nlane_sk, block_size=total_threads, m_repeat=m_repeat, num_acc_n=num_acc_n, tx=tx, lane_div_16=lane_div_16, lane_mod_16=lane_mod_16, bx_m=bx_m, by_n=by_n, n_tile_base=n_tile_base, lds_out=lds_out, frag_elem_type=frag_elem, write_row_to_lds=write_row_to_lds, precompute_row=precompute_row, store_pair=store_pair, lds_out_split=lds_out_B)
                elif const_expr(is_splitk):
                    eff_e_vec = e_vec_sk
                    acc = acc_gate
                    sk_n_offset[0] = 0
                    c_shuffle_epilog(tile_m=tile_m, tile_n=tile_n, e_vec=eff_e_vec, cshuffle_nlane=cshuffle_nlane_sk, block_size=total_threads, m_repeat=m_repeat, num_acc_n=num_acc_n, tx=tx, lane_div_16=lane_div_16, lane_mod_16=lane_mod_16, bx_m=bx_m, by_n=by_n, n_tile_base=n_tile_base, lds_out=lds_out, frag_elem_type=frag_elem, write_row_to_lds=write_row_to_lds, precompute_row=precompute_row, store_pair=store_pair, lds_out_split=lds_out_B)
                    gpu.barrier()
                    acc = acc_up
                    sk_n_offset[0] = inter_dim
                    c_shuffle_epilog(tile_m=tile_m, tile_n=tile_n, e_vec=eff_e_vec, cshuffle_nlane=cshuffle_nlane_sk, block_size=total_threads, m_repeat=m_repeat, num_acc_n=num_acc_n, tx=tx, lane_div_16=lane_div_16, lane_mod_16=lane_mod_16, bx_m=bx_m, by_n=by_n, n_tile_base=n_tile_base, lds_out=lds_out, frag_elem_type=frag_elem, write_row_to_lds=write_row_to_lds, precompute_row=precompute_row, store_pair=store_pair, lds_out_split=lds_out_B)
                else:
                    c_shuffle_epilog(tile_m=tile_m, tile_n=tile_n, e_vec=e_vec, cshuffle_nlane=cshuffle_nlane, block_size=total_threads, m_repeat=m_repeat, num_acc_n=num_acc_n, tx=tx, lane_div_16=lane_div_16, lane_mod_16=lane_mod_16, bx_m=bx_m, by_n=by_n, n_tile_base=n_tile_base, lds_out=lds_out, frag_elem_type=frag_elem, write_row_to_lds=write_row_to_lds, precompute_row=precompute_row, store_pair=store_pair, lds_out_split=lds_out_B)

            @flyc.jit
            def _gemm1_dispatch():
                blk_valid = _pst.get('blk_valid')
                exp_valid = _pst.get('exp_valid')
                is_shared_expert = _pst.get('is_shared_expert')
                if blk_valid and exp_valid:
                    if const_expr(heterogeneous_b):
                        if is_shared_expert:
                            moe_gemm1_body(shared_b=True)
                        else:
                            moe_gemm1_body(shared_b=False)
                    else:
                        moe_gemm1_body()

            def _persist_iter(mi_p):
                is_shared_expert = None
                bx = bx_persist * c_pm + mi_p
                bx_m = bx * sort_block_m
                bx_m_i32 = fx.Int32(bx_m)
                blk_valid = fx.Uint32(bx_m_i32) < fx.Uint32(num_valid_i32)
                expert_i32 = _ns_buffer_ops.buffer_load(expert_rsrc, bx, vec_width=1, dtype=_mixed_moe_gemm_2stage_common__T.i32)
                expert_idx = fx.Index(expert_i32)
                exp_valid = fx.Uint32(expert_i32) < fx.Uint32(experts)
                if const_expr(heterogeneous_b):
                    is_shared_expert = fx.Int32(expert_i32) == fx.Int32(shared_expert_id)
                _pst.update(bx=bx, bx_m=bx_m, bx_m_i32=bx_m_i32, blk_valid=blk_valid, expert_i32=expert_i32, expert_idx=expert_idx, exp_valid=exp_valid, is_shared_expert=is_shared_expert)
                _gemm1_dispatch()
                gpu.barrier()
            c0_p = fx.Index(0)
            c1_p = fx.Index(1)

            @flyc.jit
            def _run_persist():
                for mi_p, _ in range(c0_p, c_pm, c1_p, init=[]):
                    _persist_iter(mi_p)
            _run_persist()
    if heterogeneous_b:

        @flyc.kernel(name=module_name, known_block_size=[total_threads, 1, 1])
        def moe_gemm1(arg_out: fx.Pointer, arg_x: fx.Pointer, arg_w: fx.Pointer, arg_scale_x: fx.Pointer, arg_scale_w: fx.Pointer, arg_shared_w: fx.Pointer, arg_shared_scale_w: fx.Pointer, arg_sorted_token_ids: fx.Pointer, arg_expert_ids: fx.Pointer, arg_sorted_weights: fx.Pointer, arg_num_valid_ids: fx.Pointer, arg_bias: fx.Pointer, arg_out_scale_sorted: fx.Pointer, i32_tokens_in: fx.Int32, i32_n_in: fx.Int32, i32_k_in: fx.Int32, i32_size_expert_ids_in: fx.Int32, f32_situ_beta: fx.Float32, f32_situ_beta_rcp: fx.Float32, f32_situ_linear_beta: fx.Float32, f32_situ_linear_beta_rcp: fx.Float32, f32_swiglu_limit: fx.Float32):
            _emit_moe_gemm1(arg_out, arg_x, arg_w, arg_scale_x, arg_scale_w, arg_shared_w, arg_shared_scale_w, arg_sorted_token_ids, arg_expert_ids, arg_sorted_weights, arg_num_valid_ids, arg_bias, arg_out_scale_sorted, i32_tokens_in, i32_n_in, i32_k_in, i32_size_expert_ids_in, f32_situ_beta, f32_situ_beta_rcp, f32_situ_linear_beta, f32_situ_linear_beta_rcp, f32_swiglu_limit)
    else:

        @flyc.kernel(name=module_name, known_block_size=[total_threads, 1, 1])
        def moe_gemm1(arg_out: fx.Pointer, arg_x: fx.Pointer, arg_w: fx.Pointer, arg_scale_x: fx.Pointer, arg_scale_w: fx.Pointer, arg_sorted_token_ids: fx.Pointer, arg_expert_ids: fx.Pointer, arg_sorted_weights: fx.Pointer, arg_num_valid_ids: fx.Pointer, arg_bias: fx.Pointer, arg_out_scale_sorted: fx.Pointer, i32_tokens_in: fx.Int32, i32_n_in: fx.Int32, i32_k_in: fx.Int32, i32_size_expert_ids_in: fx.Int32, f32_situ_beta: fx.Float32, f32_situ_beta_rcp: fx.Float32, f32_situ_linear_beta: fx.Float32, f32_situ_linear_beta_rcp: fx.Float32, f32_swiglu_limit: fx.Float32):
            _emit_moe_gemm1(arg_out, arg_x, arg_w, arg_scale_x, arg_scale_w, arg_w, arg_scale_w, arg_sorted_token_ids, arg_expert_ids, arg_sorted_weights, arg_num_valid_ids, arg_bias, arg_out_scale_sorted, i32_tokens_in, i32_n_in, i32_k_in, i32_size_expert_ids_in, f32_situ_beta, f32_situ_beta_rcp, f32_situ_linear_beta, f32_situ_linear_beta_rcp, f32_swiglu_limit)

    def _launch_mixed_moe_gemm1(arg_out: fx.Pointer, arg_x: fx.Pointer, arg_w: fx.Pointer, arg_scale_x: fx.Pointer, arg_scale_w: fx.Pointer, arg_shared_w: fx.Pointer, arg_shared_scale_w: fx.Pointer, arg_sorted_token_ids: fx.Pointer, arg_expert_ids: fx.Pointer, arg_sorted_weights: fx.Pointer, arg_max_token_ids: fx.Pointer, arg_bias: fx.Pointer, arg_out_scale_sorted: fx.Pointer, i32_tokens_in: fx.Int32, i32_inter_in: fx.Int32, i32_k_in: fx.Int32, i32_size_expert_ids_in: fx.Int32, f32_situ_beta: fx.Float32, f32_situ_beta_rcp: fx.Float32, f32_situ_linear_beta: fx.Float32, f32_situ_linear_beta_rcp: fx.Float32, f32_swiglu_limit: fx.Float32, stream: fx.Stream):
        ctx = CompilationContext.get_current()
        inter_dim_pad_total = 2 * inter_dim_pad
        tile2_pad = 0
        if const_expr(not gate_only):
            tile_k_stage2 = tile_k // 2
            tile2_pad = (tile_k_stage2 - (inter_dim - inter_dim_pad) % tile_k_stage2) % tile_k_stage2
        inter_in = fx.Int64(i32_inter_in)
        tile_n_index = tile_n
        if const_expr(mock_gate_only or gate_up_interleave):
            gx = (inter_in - inter_dim_pad_total + tile2_pad + tile_n_index - 1) // tile_n_index
        else:
            gx = (inter_in - inter_dim_pad_total + tile2_pad + 2 * tile_n_index - 1) // tile_n_index // 2
        c_pm_l = persist_m
        gy = (fx.Int64(i32_size_expert_ids_in) + c_pm_l - 1) // c_pm_l
        if const_expr(heterogeneous_b):
            launcher = moe_gemm1(arg_out, arg_x, arg_w, arg_scale_x, arg_scale_w, arg_shared_w, arg_shared_scale_w, arg_sorted_token_ids, arg_expert_ids, arg_sorted_weights, arg_max_token_ids, arg_bias, arg_out_scale_sorted, i32_tokens_in, i32_inter_in, i32_k_in, i32_size_expert_ids_in, f32_situ_beta, f32_situ_beta_rcp, f32_situ_linear_beta, f32_situ_linear_beta_rcp, f32_swiglu_limit)
        else:
            launcher = moe_gemm1(arg_out, arg_x, arg_w, arg_scale_x, arg_scale_w, arg_sorted_token_ids, arg_expert_ids, arg_sorted_weights, arg_max_token_ids, arg_bias, arg_out_scale_sorted, i32_tokens_in, i32_inter_in, i32_k_in, i32_size_expert_ids_in, f32_situ_beta, f32_situ_beta_rcp, f32_situ_linear_beta, f32_situ_linear_beta_rcp, f32_swiglu_limit)
        if const_expr(heterogeneous_b and waves_per_eu is not None):
            wpe = int(waves_per_eu)
            for op in ctx.gpu_module_body.operations:
                if hasattr(op, 'attributes') and op.OPERATION_NAME == 'gpu.func':
                    op.attributes['rocdl.waves_per_eu'] = convert_to_mlir_attr(wpe)
        launcher.launch(grid=(gx, gy, k_batch), block=(total_threads, 1, 1), stream=stream)
    if heterogeneous_b:

        @flyc.jit
        def launch_mixed_moe_gemm1(arg_out: fx.Pointer, arg_x: fx.Pointer, arg_w: fx.Pointer, arg_scale_x: fx.Pointer, arg_scale_w: fx.Pointer, arg_shared_w: fx.Pointer, arg_shared_scale_w: fx.Pointer, arg_sorted_token_ids: fx.Pointer, arg_expert_ids: fx.Pointer, arg_sorted_weights: fx.Pointer, arg_max_token_ids: fx.Pointer, arg_bias: fx.Pointer, arg_out_scale_sorted: fx.Pointer, i32_tokens_in: fx.Int32, i32_inter_in: fx.Int32, i32_k_in: fx.Int32, i32_size_expert_ids_in: fx.Int32, f32_situ_beta: fx.Float32, f32_situ_beta_rcp: fx.Float32, f32_situ_linear_beta: fx.Float32, f32_situ_linear_beta_rcp: fx.Float32, f32_swiglu_limit: fx.Float32, stream: fx.Stream):
            _launch_mixed_moe_gemm1(arg_out, arg_x, arg_w, arg_scale_x, arg_scale_w, arg_shared_w, arg_shared_scale_w, arg_sorted_token_ids, arg_expert_ids, arg_sorted_weights, arg_max_token_ids, arg_bias, arg_out_scale_sorted, i32_tokens_in, i32_inter_in, i32_k_in, i32_size_expert_ids_in, f32_situ_beta, f32_situ_beta_rcp, f32_situ_linear_beta, f32_situ_linear_beta_rcp, f32_swiglu_limit, stream)
    else:

        @flyc.jit
        def launch_mixed_moe_gemm1(arg_out: fx.Pointer, arg_x: fx.Pointer, arg_w: fx.Pointer, arg_scale_x: fx.Pointer, arg_scale_w: fx.Pointer, arg_sorted_token_ids: fx.Pointer, arg_expert_ids: fx.Pointer, arg_sorted_weights: fx.Pointer, arg_max_token_ids: fx.Pointer, arg_bias: fx.Pointer, arg_out_scale_sorted: fx.Pointer, i32_tokens_in: fx.Int32, i32_inter_in: fx.Int32, i32_k_in: fx.Int32, i32_size_expert_ids_in: fx.Int32, f32_situ_beta: fx.Float32, f32_situ_beta_rcp: fx.Float32, f32_situ_linear_beta: fx.Float32, f32_situ_linear_beta_rcp: fx.Float32, f32_swiglu_limit: fx.Float32, stream: fx.Stream):
            _launch_mixed_moe_gemm1(arg_out, arg_x, arg_w, arg_scale_x, arg_scale_w, arg_w, arg_scale_w, arg_sorted_token_ids, arg_expert_ids, arg_sorted_weights, arg_max_token_ids, arg_bias, arg_out_scale_sorted, i32_tokens_in, i32_inter_in, i32_k_in, i32_size_expert_ids_in, f32_situ_beta, f32_situ_beta_rcp, f32_situ_linear_beta, f32_situ_linear_beta_rcp, f32_swiglu_limit, stream)
    return launch_mixed_moe_gemm1

# ---- inlined: mxfp4_gemm_common ----
import flydsl.expr as fx
from flydsl.expr import math as fmath
from flydsl.expr.typing import Float4E2M1FN, Float8E4M3FN, T as _mxfp4_gemm_common__T
kStages = 2
kBS_stride_k0_dw = 64

def _udiv(x, d):
    return fx.Int32(fx.Uint32(x) // fx.Uint32(d))

def _lds_swizzle_mask(row, row_bytes=128):
    """XOR16 swizzle for an FP4 LDS row of `row_bytes`; permutes its 16-byte columns."""
    assert row_bytes in (64, 128), f'unsupported FP4 LDS row width {row_bytes}'
    return (row & fx.Int32(2 * (row_bytes // 16) - 2)) << fx.Int32(3)

def lds_swizzle_mask_f8(row, row_bytes):
    """XOR16 swizzle for an FP8 LDS row whose width is 128 or 256 bytes."""
    return (row & row_bytes // 16 - 1) << 4

def lds_dma_dst(base_i32, byte_off_i32, elem_ty=None, align=16):
    """LDS dst view for buffer_load_lds DMA (AddressSpace.Shared = LDS enum 2, not addrspace 3)."""
    if elem_ty is None:
        elem_ty = _mxfp4_gemm_common__T.i32
    lds_ptr_ty = fx.PointerType.get(elem_ty, fx.AddressSpace.Shared, align)
    lds_ptr = fx.inttoptr(lds_ptr_ty, fx.Int32(base_i32 + byte_off_i32))
    return fx.make_view(lds_ptr, fx.make_layout(1, 1))

def global_typed_ptr(arg, elem_ty, align=4, *, byte_offset=None):
    """Typed global fx.Pointer over a raw i64 device address; index in ELEMENTS (ptr[i]), not bytes."""
    ptr_ty = fx.PointerType.get(elem_ty, fx.AddressSpace.Global, align)
    if byte_offset is not None:
        byte_ptr_ty = fx.PointerType.get(_mxfp4_gemm_common__T.i8, fx.AddressSpace.Global, align)
        base = fx.inttoptr(byte_ptr_ty, fx.Int64(arg))
        return fx.recast_iter(ptr_ty, fx.add_offset(base, byte_offset))
    return fx.inttoptr(ptr_ty, fx.Int64(arg))

def lds_typed_ptr(base_i32, elem_ty, align=4, *, byte_offset=None):
    """Typed LDS (Shared) fx.Pointer over an i32 LDS base; index in ELEMENTS (ptr[i]), not bytes."""
    ptr_ty = fx.PointerType.get(elem_ty, fx.AddressSpace.Shared, align)
    if byte_offset is not None:
        byte_ptr_ty = fx.PointerType.get(_mxfp4_gemm_common__T.i8, fx.AddressSpace.Shared, align)
        base = fx.inttoptr(byte_ptr_ty, fx.Int32(base_i32))
        return fx.recast_iter(ptr_ty, fx.add_offset(base, byte_offset))
    return fx.inttoptr(ptr_ty, fx.Int32(base_i32))

def lds_vec_load(base_i32, byte_off_i32, result_type, elem_ty, align=4):
    """Typed LDS ds-read at a BYTE offset from the i32 LDS base; mirrors raw llvm.load (vector or scalar)."""
    elem_ir_ty = elem_ty.ir_type if hasattr(elem_ty, 'ir_type') else elem_ty
    ptr = lds_typed_ptr(base_i32, elem_ir_ty, align=align, byte_offset=byte_off_i32)
    return fx.ptr_load(ptr, result_type=result_type)

def lds_dma_atom_128():
    """BufferCopyLDS128b copy-atom (16B global->LDS DMA chunk)."""
    return fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)

def flat_buffer_view(arg, base_elems, elem_ty, *, align, elem_bytes, fold=True, num_records_bytes=None):
    """Flat buffer-tensor view over a RAW i64 addr; fold=True folds wave-uniform base to a VGPR voffset, fold=False keeps per-lane offset + num_records_bytes for OOB-zero."""
    ptr_ty = fx.PointerType.get(elem_ty, fx.AddressSpace.Global, align)
    if fold:
        base = fx.Uint32(fx.rocdl.readfirstlane(_mxfp4_gemm_common__T.i32, base_elems))
        off_i64 = fx.Uint64(base)
        base_iter = fx.inttoptr(ptr_ty, fx.Uint64(arg) + off_i64 * fx.Uint64(elem_bytes))
    else:
        base_iter = fx.inttoptr(ptr_ty, fx.Int64(arg))
    view = fx.Tensor(fx.make_view(base_iter, fx.make_layout((1, 1), (1, 1))))
    if num_records_bytes is not None:
        return fx.rocdl.make_buffer_tensor(view, num_records_bytes=num_records_bytes)
    return fx.rocdl.make_buffer_tensor(view, max_size=True)

def _fabs_f32(x):
    return fmath.absf(x)

def _e8m0_roundup(amax_f32, max_norm=6.0):
    wi = (amax_f32 * fx.Float32(1.0 / float(max_norm))).bitcast(fx.Int32)
    bexp = (wi + fx.Int32(8388607)).shrui(fx.Int32(23)) & fx.Int32(255)
    lt = fx.Uint32(bexp) < 254
    return lt.select(bexp, fx.Int32(254))

def _e8m0_from_amax(amax_f32, max_norm=6.0):
    e8m0 = _e8m0_roundup(amax_f32, max_norm=max_norm)
    qscale = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
    return (e8m0, qscale)

def _umax_i32(a, b):
    is_gt = fx.Uint32(a) > fx.Uint32(b)
    return is_gt.select(a, b)

def _dpp_umax_step(a32, dpp_ctrl):
    swapped = _ns_dpp_utils.update_dpp_i32(a32, a32, dpp_ctrl, 15, 15, True)
    return _umax_i32(a32, fx.Int32(swapped))

def _inline_dpp_quad_amax(a32):
    return _dpp_umax_step(_dpp_umax_step(a32, 177), 78)

def _inline_dpp_pair_amax(a32):
    return _dpp_umax_step(a32, 177)
FP8OUT_SCALE_BLK = 32
FP8OUT_PITCH_ALIGN = 64

# ---- inlined: mxmoe_gemm_v2 ----
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith as _arith
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import BFloat16, Float4E2M1FN, Float8E4M3FN, Float32, Int8, Int16, Int32, T as _mxmoe_gemm_v2__T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.typing import as_ir_value as _raw
_FP8_E8M0_SHIFT = 7
_FP4_E8M0_SHIFT = 2
_G2_EPI_LANES = 32

def bq_view(arg_bq, row_elems, KH4, K_TILES_TOTAL, K_HALVES):
    """Layout view over preshuffled B for one N-row tile."""
    col_base = rocdl.readfirstlane(_mxmoe_gemm_v2__T.i32, _raw(row_elems) * fx.Int32(KH4))
    i32_ptr_ty = fx.PointerType.get(_mxmoe_gemm_v2__T.i32, address_space=fx.AddressSpace.Global, alignment=16)
    off_i64 = fx.Int64(col_base)
    base_iter = fx.inttoptr(i32_ptr_ty, fx.Int64(arg_bq) + off_i64 * 4)
    shape = (4, 16, K_TILES_TOTAL, K_HALVES, 4)
    view = fx.Tensor(fx.make_view(base_iter, fx.make_layout(shape, (64, 4, K_HALVES * 256, 256, 1))))
    return fx.rocdl.make_buffer_tensor(view, max_size=False)

def bq_view_fp8(arg_bq, row_elems, KH4, K_TILES_TOTAL, K_HALVES):
    """Layout view over preshuffled FP8 B; pair selects two 16B cells per MFMA."""
    base = bq_view(arg_bq, row_elems, KH4, K_TILES_TOTAL * 2, K_HALVES)
    shape = (4, 16, K_TILES_TOTAL, K_HALVES, 2, 4)
    stride = (64, 4, K_HALVES * 2 * 256, 2 * 256, 256, 1)
    return fx.Tensor(fx.make_view(fx.get_iter(base), fx.make_layout(shape, stride)))

def scale_view(arg_scale, base_dw, K_TILES_TOTAL, k0_stride_dw=64, num_records_bytes=None):
    """Layout view over an e8m0 scale buffer with an optional byte bound."""
    base_dw = rocdl.readfirstlane(_mxmoe_gemm_v2__T.i32, _raw(base_dw))
    i32_ptr_ty = fx.PointerType.get(_mxmoe_gemm_v2__T.i32, address_space=fx.AddressSpace.Global, alignment=4)
    off_i64 = fx.Int64(base_dw)
    base_iter = fx.inttoptr(i32_ptr_ty, fx.Int64(arg_scale) + off_i64 * 4)
    shape = (4, 16, K_TILES_TOTAL, 1)
    stride = (16, 1, k0_stride_dw, 1)
    view = fx.Tensor(fx.make_view(base_iter, fx.make_layout(shape, stride)))
    if num_records_bytes is not None:
        return fx.rocdl.make_buffer_tensor(view, num_records_bytes=num_records_bytes)
    return fx.rocdl.make_buffer_tensor(view, max_size=False)

def scale_mma_atoms(a_dtype, b_dtype):
    """16 (opselA,opselB) scaled-MFMA atoms for FP4/FP8 operands."""
    elem_a = Float8E4M3FN if a_dtype == 'fp8' else Float4E2M1FN
    elem_b = Float8E4M3FN if b_dtype == 'fp8' else Float4E2M1FN
    return {(osa, osb): fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, elem_a, elem_b, opsel_a=osa, opsel_b=osb)) for osa in range(4) for osb in range(4)}

def mma_one_j(J, in_b, sa, sb, bq_frags_kt, a_frags, c_frags, atoms, i0=0, single_rg=False, rg_off=0, k_halves=2):
    """One J-cluster of scaled MFMAs over a 32-row A-scale group (row-groups i0, i0+1); each is
    an fx.gemm on i32 A/B frags (fp8 A = i32<8:1>, fp4 A = i32<4:1>), e8m0 words on scale_a/scale_b.
    sa: 32-row A-scale reg. single_rg (BM16): one 16-row group, rg_off picks its byte.
    """
    row_groups = (rg_off,) if const_expr(single_rg) else range(2)
    for k in range(k_halves):
        for im in row_groups:
            i = i0 if const_expr(single_rg) else i0 + im
            fx.gemm(atoms[2 * k + im, 2 * k + in_b], c_frags[i][J], a_frags[i][k], bq_frags_kt[J][k], c_frags[i][J], scale_a=sa, scale_b=sb)

def issue_a_load_lds_dt(arg_aq, aq_num_records, s_aq_base, slot, kt, m_row, wave, lane, is_f8, KH_TILE_A, K_BYTES, BM=32, resolved_rows=()):
    """A->LDS DMA for one K-tile; gemm2 A is the already-sorted row, OOB-zero via the flat buffer view bounds."""
    lanes_per_row = KH_TILE_A // 16
    rows_per_call = 64 // lanes_per_row
    a_lane_row = lane // lanes_per_row
    rows_per_wave = BM // 4
    partial_wave_gather = rows_per_wave < rows_per_call
    if const_expr(partial_wave_gather):
        n_gather_calls = BM // rows_per_call
        gather_base_row = wave % fx.Int32(n_gather_calls) * rows_per_call
        n_row_groups = 1
    else:
        gather_base_row = wave * rows_per_wave
        n_row_groups = rows_per_wave // rows_per_call
    lane_col = lane % lanes_per_row * 16
    atom = lds_dma_atom_128()
    src = flat_buffer_view(arg_aq, None, _mxmoe_gemm_v2__T.i32, align=16, elem_bytes=4, fold=False, num_records_bytes=aq_num_records)
    for g in range_constexpr(n_row_groups):
        lds_row = gather_base_row + g * rows_per_call
        mask = lds_swizzle_mask_f8(lds_row + a_lane_row, KH_TILE_A) if const_expr(is_f8) else _lds_swizzle_mask(lds_row + a_lane_row, KH_TILE_A)
        sorted_row = m_row + lds_row + a_lane_row
        car = resolved_rows[g] if const_expr(len(resolved_rows) > 0) else sorted_row
        voffset = (lane_col ^ mask) + car * K_BYTES
        off = fx.Int32(slot * (BM * KH_TILE_A)) + lds_row * KH_TILE_A
        v_e = (voffset + kt * KH_TILE_A).shrui(fx.Int32(2))
        fx.copy(atom, src[v_e, None], lds_dma_dst(s_aq_base, off, elem_ty=_mxmoe_gemm_v2__T.i32, align=16))

@flyc.jit
def gemm2_body_v2(lds_base_i32, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_stids, arg_sweights, arg_bias, i32_M, i32_max_m_blocks, arg_out, bx_i32, lane, wave, arg_aq, i32_inter, i32_hidden, *, BM, BN=256, BK=256, use_nt, INTER_MAX, aStages, a_slot_alias=False, a_dtype, b_dtype, use_reduce=False, topk=1, SBM=None, mn_idx=None, g2_bhoist=True, g2_ascale_pf=True, g2_bf16_lds=False, route_out_fp8=False, route_out_fp4=False, g2_defer_weight=0, g2_out_pitch_align=0, g2_scale_blk=8, g2_epi_lanes=None, g2_apre=False, enable_bias=False, nonatomic=False, scatter_out_fp4=False, scatter_lds_pairs=False, arg_out_scale=None, g2_prefetch_ids=False, reduce_store_cache_modifier=None, resolved_input_rows=(), output_n_base=0, output_width=None, write_limit=None):
    if SBM is None:
        SBM = BM
    kMChunks = BM // 16
    kHalves = BK // 128
    tilesPerScaleChunk = 256 // BK
    numAccN = BN // 4 // 16
    nPairs = max(1, numAccN // 2)
    is_bm16 = BM < 32
    kScaleSubBlocks = max(1, kMChunks // 2)
    is_f8_a = a_dtype == 'fp8'
    is_f8_b = b_dtype == 'fp8'
    B_NDW = 8 if is_f8_b else 4
    a_pack = 1 if is_f8_a else 2
    KH_TILE_A = BK // a_pack
    slot_bytes = BM * KH_TILE_A
    K_rt = fx.Int32(i32_inter)
    K_BYTES = _udiv(K_rt, fx.Int32(a_pack))
    kc_rt = _udiv(K_rt + 255, fx.Int32(256))
    kAS_per_chunk_dw = kc_rt * fx.Int32(64)
    kBS_stride_n0_dw = kc_rt * fx.Int32(64)
    N_OUT_rt = fx.Int32(i32_hidden)
    kbs_per_expert_dw = _udiv(N_OUT_rt, fx.Int32(32)) * kBS_stride_n0_dw
    num_n_blocks = _udiv(N_OUT_rt, fx.Int32(BN))
    KH4 = _udiv(K_rt, fx.Int32(4 if is_f8_b else 8))
    K_TILES_MAX = INTER_MAX // BK
    K_SCALE_CHUNKS_MAX = (INTER_MAX + 255) // 256
    if const_expr(mn_idx is not None):
        m_block_idx, n_block_idx = mn_idx
    else:
        m_block_idx = _udiv(bx_i32, num_n_blocks)
        n_block_idx = bx_i32 - m_block_idx * num_n_blocks
    eids_ptr = global_typed_ptr(arg_eids, _mxmoe_gemm_v2__T.i32)
    m_row = m_block_idx * BM
    if const_expr(SBM == BM):
        e = rocdl.readfirstlane(_mxmoe_gemm_v2__T.i32, _raw(eids_ptr[m_block_idx]))
    else:
        e = rocdl.readfirstlane(_mxmoe_gemm_v2__T.i32, _raw(eids_ptr[_udiv(m_row, fx.Int32(SBM))]))
    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16
    s_aq_base = lds_base_i32
    lds_acc_base = lds_base_i32
    mma_atoms = scale_mma_atoms(a_dtype, b_dtype)
    if const_expr(len(resolved_input_rows) > 0):
        aq_num_records = fx.Int64(i32_M) * fx.Int64(topk) * fx.Int64(K_BYTES)
    else:
        aq_num_records = fx.Int64(i32_max_m_blocks) * fx.Int64(BM) * fx.Int64(K_BYTES)
    A_NDW = 8 if is_f8_a else 4
    a_frags = [[fx.make_rmem_tensor(A_NDW, Int32) for _ in range_constexpr(kHalves)] for _ in range_constexpr(kMChunks)]

    def issue_a_load_lds(slot, kt):
        issue_a_load_lds_dt(arg_aq, aq_num_records, s_aq_base, slot, kt, m_row, wave, lane, is_f8_a, KH_TILE_A, K_BYTES, BM=BM, resolved_rows=resolved_input_rows)

    def issue_a_ds_read(slot):
        for k in range_constexpr(kHalves):
            for i in range_constexpr(kMChunks):
                lds_row = lane_mod_16 + i * 16
                row_off = fx.Int32(slot * slot_bytes) + lds_row * KH_TILE_A
                if const_expr(is_f8_a):
                    mask = lds_swizzle_mask_f8(lane_mod_16, KH_TILE_A)
                    col0 = lane_div_16 * 16 + k * 128
                    col_lo = col0 ^ mask
                    col_hi = col0 + 64 ^ mask
                    lo = Vec(lds_vec_load(s_aq_base, row_off + col_lo, Vec.make_type(2, fx.Int64), fx.Int64, align=16))
                    hi = Vec(lds_vec_load(s_aq_base, row_off + col_hi, Vec.make_type(2, fx.Int64), fx.Int64, align=16))
                    a64 = Vec.from_elements([lo[0], lo[1], hi[0], hi[1]], fx.Int64)
                    a_frags[i][k].store(a64.bitcast(fx.Int32))
                else:
                    mask = _lds_swizzle_mask(lane_mod_16, KH_TILE_A)
                    lds_col = lane_div_16 * 16 + k * 64 ^ mask
                    vec = lds_vec_load(s_aq_base, row_off + lds_col, Vec.make_type(4, fx.Int32), fx.Int32, align=16)
                    a_frags[i][k].store(Vec(vec))
    sc_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), 32)
    asc_per_mb = fx.Int32(kScaleSubBlocks) * kAS_per_chunk_dw * fx.Int32(4)
    asc_num = fx.Int64(i32_max_m_blocks) * fx.Int64(asc_per_mb)
    scale_chunk0 = m_block_idx if const_expr(is_bm16 and SBM == BM) else m_row // fx.Int32(32)

    def make_ascale_view(sub):
        base_dw = (scale_chunk0 + fx.Int32(sub)) * kAS_per_chunk_dw
        nrec = asc_num - fx.Int64(base_dw) * 4
        return scale_view(arg_ascale, base_dw, K_SCALE_CHUNKS_MAX, k0_stride_dw=64, num_records_bytes=nrec)
    ascale_views = [make_ascale_view(sub) for sub in range_constexpr(kScaleSubBlocks)]
    sc_frag_tmpl = ascale_views[0][0, 0, 0, None]

    def scale_chunk_tile(kt):
        return kt if const_expr(tilesPerScaleChunk == 1) else _udiv(kt, fx.Int32(tilesPerScaleChunk))

    def load_a_scale_tile(kt):
        chunk_kt = scale_chunk_tile(kt)
        out = []
        for sub in range_constexpr(kScaleSubBlocks):
            saf = fx.make_fragment_like(sc_frag_tmpl)
            fx.copy(sc_copy_atom, ascale_views[sub][lane_div_16, lane_mod_16, chunk_kt, None], saf)
            scale = Vec(saf.load())[0]
            if const_expr(is_bm16 and SBM != BM):
                scale_shift = (m_row // 16 & fx.Int32(1)) * fx.Int32(8)
                scale = scale.shrui(scale_shift) & fx.Int32(16711935)
            out.append(scale)
        return out
    b_catom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2 if use_nt else 0), 32)

    def make_bq_view(j):
        col = n_block_idx * BN + wave * (BN // 4) + j * 16
        if const_expr(is_f8_b):
            return bq_view_fp8(arg_bq, e * N_OUT_rt + col, KH4, K_TILES_MAX, kHalves)
        return bq_view(arg_bq, e * N_OUT_rt + col, KH4, K_TILES_MAX, kHalves)
    bq_views = [make_bq_view(j) for j in range_constexpr(numAccN)]
    mni_base = n_block_idx * (BN // 16 // 2) + wave * (BN // 64 // 2)
    bscale_views = [scale_view(arg_bscale, e * kbs_per_expert_dw + (mni_base + mw) * kBS_stride_n0_dw, K_SCALE_CHUNKS_MAX, k0_stride_dw=kBS_stride_k0_dw) for mw in range_constexpr(nPairs)]
    frag_tmpl = None if const_expr(is_f8_b) else bq_views[0][0, 0, 0, 0, None]

    def issue_b_value_load(dst, j, half, kt_rt):
        if const_expr(is_f8_b):
            lo = fx.make_rmem_tensor(4, Int32)
            hi = fx.make_rmem_tensor(4, Int32)
            fx.copy(b_catom, bq_views[j][lane_div_16, lane_mod_16, kt_rt, half, 0, None], lo)
            fx.copy(b_catom, bq_views[j][lane_div_16, lane_mod_16, kt_rt, half, 1, None], hi)
            lo_v = fx.memref_load_vec(lo)
            hi_v = fx.memref_load_vec(hi)
            dst.store(lo_v.shuffle(hi_v, list(range(B_NDW))))
        else:
            fx.copy(b_catom, bq_views[j][lane_div_16, lane_mod_16, kt_rt, half, None], dst)

    def issue_bscale_into(bsf, chunk_kt):
        for mw in range_constexpr(nPairs):
            fx.copy(sc_copy_atom, bscale_views[mw][lane_div_16, lane_mod_16, chunk_kt, None], bsf[mw])

    def issue_b_load_into(bqf, bsf, kt_rt):
        for j in range_constexpr(numAccN):
            for half in range_constexpr(kHalves):
                issue_b_value_load(bqf[j][half], j, half, kt_rt)
        if const_expr(bsf is not None):
            issue_bscale_into(bsf, scale_chunk_tile(kt_rt))

    def make_bq_fragments():
        if const_expr(is_f8_b):
            return [[fx.make_rmem_tensor(B_NDW, Int32) for _ in range_constexpr(kHalves)] for _ in range_constexpr(numAccN)]
        return [[fx.make_fragment_like(frag_tmpl) for _ in range_constexpr(kHalves)] for _ in range_constexpr(numAccN)]

    def make_scale_fragments(count):
        return [fx.make_fragment_like(sc_frag_tmpl) for _ in range_constexpr(count)]

    def shift_scale_word(scale, kt_rt):
        if const_expr(tilesPerScaleChunk == 1):
            return scale
        scale_shift = kt_rt % fx.Int32(tilesPerScaleChunk) * fx.Int32(16)
        return scale.shrui(scale_shift)

    def mfma_cluster(bqf, bsf, sa, kt_rt, interleave=None):
        sa = [shift_scale_word(sa[sub], kt_rt) for sub in range_constexpr(kScaleSubBlocks)]
        sb_words = [shift_scale_word(Vec(bsf[mni].load())[0], kt_rt) for mni in range_constexpr(nPairs)]
        for J in range_constexpr(numAccN):
            mni, in_b = (J // 2, J % 2)
            sb = sb_words[mni]
            if const_expr(is_bm16):
                mma_one_j(J, in_b, sa[0], sb, bqf, a_frags, c_frags, mma_atoms, i0=0, single_rg=True, k_halves=kHalves)
            else:
                for sub in range_constexpr(kScaleSubBlocks):
                    mma_one_j(J, in_b, sa[sub], sb, bqf, a_frags, c_frags, mma_atoms, i0=2 * sub, k_halves=kHalves)
            if const_expr(interleave is not None and J > 0):
                interleave[J - 1]()
        if const_expr(interleave is not None):
            interleave[numAccN - 1]()
    zero4 = fx.full(4, 0.0, Float32)
    c_frags = [[fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(numAccN)] for _ in range_constexpr(kMChunks)]
    for i in range_constexpr(kMChunks):
        for J in range_constexpr(numAccN):
            c_frags[i][J].store(zero4)

    def _epilog(accm, **kw):
        atomic_bf16_epilog(lds_acc_base, accm, arg_out, arg_stids, arg_sweights, arg_bias, e, m_row, n_block_idx, wave, lane, i32_M, BM, N_OUT_rt, BN=BN, use_reduce=use_reduce, topk=topk, SBM=SBM, g2_bf16_lds=g2_bf16_lds, route_out_fp8=route_out_fp8, route_out_fp4=route_out_fp4, g2_defer_weight=g2_defer_weight, g2_out_pitch_align=g2_out_pitch_align, g2_scale_blk=g2_scale_blk, g2_epi_lanes=g2_epi_lanes, enable_bias=enable_bias, output_n_base=output_n_base, output_width=output_width, reduce_store_cache_modifier=reduce_store_cache_modifier, write_limit=write_limit, **kw)

    def load_epilog_ids():
        EPI_LANES = _G2_EPI_LANES if g2_epi_lanes is None else int(g2_epi_lanes)
        EPI_ROWS = 256 // EPI_LANES
        M_REPS = BM // EPI_ROWS
        m_lane = fx.Int32(gpu.thread_id('x')) // EPI_LANES
        stids = flat_buffer_view(arg_stids, None, _mxmoe_gemm_v2__T.i32, align=4, elem_bytes=4, fold=False)
        load_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Int32)
        packed = []
        for mr in range_constexpr(M_REPS):
            sorted_pos = m_row + mr * EPI_ROWS + m_lane
            frag = fx.make_rmem_tensor(1, Int32)
            fx.copy(load_i32, stids[None, sorted_pos], frag)
            packed.append(frag.load()[0])
        return packed
    g2_interleave = const_expr(g2_bf16_lds and (not nonatomic) and (output_width is None))
    g2_prefetch_ids = const_expr(g2_prefetch_ids and g2_interleave and use_reduce and route_out_fp8 and bool(g2_defer_weight))
    prefetched_ids = None
    epi_thunks = [] if const_expr(g2_interleave) else None
    if const_expr(g2_interleave):
        _epilog(c_frags, emit_thunks=epi_thunks)
    if const_expr(nonatomic):
        KT = K_TILES_MAX
        a_all_resident = const_expr((aStages if g2_apre else kStages) >= KT)
        if const_expr(a_all_resident):
            sa = [load_a_scale_tile(fx.Int32(S)) for S in range_constexpr(KT)]
            b = [make_bq_fragments() for _ in range_constexpr(KT)]
            bs = []
            for S in range_constexpr(KT):
                bsf = make_scale_fragments(nPairs)
                issue_bscale_into(bsf, scale_chunk_tile(fx.Int32(S)))
                bs.append(bsf)
            issue_b_load_into(b[0], None, fx.Int32(0))
            gpu.barrier()
            nDsPerTile = kMChunks * kHalves
            nBPerTile = numAccN * kHalves
            nMfmaPerTile = numAccN * kScaleSubBlocks * 2 * kHalves
            nNextB = (KT - 1) * nBPerTile
            for n in range_constexpr(nDsPerTile):
                rocdl.sched_dsrd(2)
                if const_expr(n < nNextB):
                    rocdl.sched_vmem(1)
            for _ in range_constexpr(KT * nMfmaPerTile):
                rocdl.sched_dsrd(2)
                rocdl.sched_mfma(1)
            for S in range_constexpr(KT):
                issue_a_ds_read(fx.Int32(S % aStages))
                if const_expr(S + 1 < KT):
                    issue_b_load_into(b[S + 1], None, fx.Int32(S + 1))
                mfma_cluster(b[S], bs[S], sa[S], fx.Int32(S))
        else:
            sa = [load_a_scale_tile(fx.Int32(S)) for S in range_constexpr(KT)]
            bs = []
            for S in range_constexpr(KT):
                bsf = make_scale_fragments(nPairs)
                issue_bscale_into(bsf, scale_chunk_tile(fx.Int32(S)))
                bs.append(bsf)
            cur_bqf = make_bq_fragments()
            nxt_bqf = make_bq_fragments()
            issue_b_load_into(cur_bqf, None, fx.Int32(0))
            nDsPerTile = kMChunks * kHalves
            nBPerTile = numAccN * kHalves
            nMfmaPerJ = kHalves if is_bm16 else kScaleSubBlocks * 2 * kHalves
            nMfmaPerTile = numAccN * nMfmaPerJ
            rows_per_call = 64 // (KH_TILE_A // 16)
            rows_per_wave = BM // 4
            nA = 1 if rows_per_wave < rows_per_call else rows_per_wave // rows_per_call
            nDsPerGroup = max(1, (nDsPerTile + numAccN - 1) // numAccN)
            nDsGroups = (nDsPerTile + nDsPerGroup - 1) // nDsPerGroup
            nMfmaPerVmem = 4
            nPrologueVmem = kStages * nA + KT * (kScaleSubBlocks + nPairs) + nBPerTile
            nVmem0 = nPrologueVmem + (nBPerTile if const_expr(KT > 1) else 0)
            nVmemPerDs0 = max(1, (nVmem0 + nDsPerTile - 1) // nDsPerTile)
            fenced = -1
            issued = kStages - 1
            for kt in range_constexpr(KT):
                prefetch_a = const_expr(kt + kStages < KT)
                if const_expr(kt > fenced):
                    gpu.barrier()
                    fenced = issued
                if const_expr(kt == 0):
                    for _ in range_constexpr(nDsPerTile):
                        rocdl.sched_vmem(nVmemPerDs0)
                        rocdl.sched_dsrd(1)
                else:
                    nAVmem = nA if const_expr(kt - 1 + kStages < KT) else 0
                    nBVmem = nBPerTile if const_expr(kt + 1 < KT) else 0
                    for _ in range_constexpr(nAVmem + nBVmem):
                        rocdl.sched_mfma(nMfmaPerVmem)
                        rocdl.sched_vmem(1)
                    nMfmaLeft = max(1, (nMfmaPerTile - nMfmaPerVmem * (nAVmem + nBVmem)) // nDsGroups)
                    for _ in range_constexpr(nDsGroups):
                        rocdl.sched_mfma(nMfmaLeft)
                        rocdl.sched_dsrd(nDsPerGroup)
                if const_expr(kt + 1 < KT):
                    issue_b_load_into(nxt_bqf, None, fx.Int32(kt + 1))
                issue_a_ds_read(fx.Int32(kt % aStages))
                if prefetch_a:
                    if const_expr(a_slot_alias):
                        gpu.barrier()
                        fenced = issued
                    issue_a_load_lds(fx.Int32((kt + kStages) % aStages), fx.Int32(kt + kStages))
                    issued = kt + kStages
                mfma_cluster(cur_bqf, bs[kt], sa[kt], fx.Int32(kt))
                cur_bqf, nxt_bqf = (nxt_bqf, cur_bqf)
    else:
        KT = K_TILES_MAX
        for i in range_constexpr(kMChunks):
            for J in range_constexpr(numAccN):
                c_frags[i][J].store(zero4)
        cur_bqf = make_bq_fragments()
        nxt_bqf = make_bq_fragments()
        chunk_of = [kt // tilesPerScaleChunk for kt in range(KT)]
        n_slots = min(2, chunk_of[-1] + 1)
        bsf_slots = [make_scale_fragments(nPairs) for _ in range_constexpr(n_slots)]
        saf_slots = None
        if const_expr(g2_ascale_pf):
            saf_slots = [make_scale_fragments(kScaleSubBlocks) for _ in range_constexpr(n_slots)]

        def _ks_issue_ascale(saf, kt_rt):
            sa_t = load_a_scale_tile(kt_rt)
            for sub in range_constexpr(kScaleSubBlocks):
                saf[sub].store(Vec.from_elements([sa_t[sub]], Int32))

        def _ks_issue_scales(kt):
            slot = chunk_of[kt] % n_slots
            issue_bscale_into(bsf_slots[slot], scale_chunk_tile(fx.Int32(kt)))
            if const_expr(g2_ascale_pf):
                _ks_issue_ascale(saf_slots[slot], fx.Int32(kt))

        def _ks_prefetch(kt):
            issue_b_load_into(nxt_bqf, None, fx.Int32(kt))
            if const_expr(kt == 0 or chunk_of[kt] != chunk_of[kt - 1]):
                _ks_issue_scales(kt)
        issue_b_load_into(cur_bqf, None, fx.Int32(0))
        _ks_issue_scales(0)
        rocdl.sched_barrier(0)
        a_all_resident = const_expr((aStages if g2_apre else kStages) >= KT)
        if const_expr(a_all_resident):
            gpu.barrier()
        for kt in range_constexpr(KT):
            kt_rt = fx.Int32(kt)
            cur_bsf = bsf_slots[chunk_of[kt] % n_slots]
            if const_expr(g2_bhoist) and const_expr(kt + 1 < KT):
                _ks_prefetch(kt + 1)
            if const_expr(not a_all_resident):
                gpu.barrier()
            issue_a_ds_read(fx.Int32(kt % aStages))
            if const_expr(not a_all_resident and kt + kStages < KT):
                if const_expr(a_slot_alias):
                    gpu.barrier()
                issue_a_load_lds(fx.Int32((kt + kStages) % aStages), fx.Int32(kt + kStages))
            if const_expr(g2_ascale_pf):
                cur_saf = saf_slots[chunk_of[kt] % n_slots]
                sa = [Vec(cur_saf[sub].load())[0] for sub in range_constexpr(kScaleSubBlocks)]
            else:
                sa = load_a_scale_tile(kt_rt)
            if const_expr(not g2_bhoist) and const_expr(kt + 1 < KT):
                _ks_prefetch(kt + 1)
            _il = epi_thunks if const_expr(kt == KT - 1) else None
            if const_expr(g2_interleave and kt == KT - 1):
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                gpu.barrier()
            rocdl.sched_barrier(0)
            if const_expr(g2_prefetch_ids and kt == KT - 1):
                prefetched_ids = load_epilog_ids()
                rocdl.sched_barrier(0)
            rocdl.s_setprio(1)
            mfma_cluster(cur_bqf, cur_bsf, sa, kt_rt, interleave=_il)
            rocdl.s_setprio(0)
            rocdl.sched_barrier(0)
            cur_bqf, nxt_bqf = (nxt_bqf, cur_bqf)
    if const_expr(nonatomic and scatter_out_fp4):
        nonatomic_mxfp4_epilog(lds_acc_base, [[c_frags[i][J].load() for J in range(numAccN)] for i in range(kMChunks)], arg_out, arg_out_scale, m_row, n_block_idx, wave, lane, N_OUT_rt, BN, kMChunks)
    elif const_expr(nonatomic and scatter_lds_pairs):
        gpu.barrier()
        nonatomic_bf16_epilog_lds_pairs([[c_frags[i][J].load() for J in range(numAccN)] for i in range(kMChunks)], lds_base_i32, arg_out, m_row, n_block_idx, wave, lane, N_OUT_rt, BM, BN, kMChunks)
    elif const_expr(nonatomic):
        nonatomic_bf16_epilog([[c_frags[i][J].load() for J in range(numAccN)] for i in range(kMChunks)], arg_out, m_row, n_block_idx, wave, lane, N_OUT_rt, BN, kMChunks, arg_bias=arg_bias, expert_id=e, enable_bias=enable_bias)
    elif const_expr(g2_interleave):
        rocdl.s_waitcnt(lgkmcnt=0)
        gpu.barrier()
        _epilog(None, lds_ready=True, prefetched_ids=prefetched_ids)
    else:
        _epilog([[c_frags[i][J].load() for J in range(numAccN)] for i in range(kMChunks)])

def atomic_bf16_epilog(lds_acc_base, accm, arg_out, arg_stids, arg_sweights, arg_bias, expert_id, m_row, n_block_idx, wave, lane, i32_M, BM, N_OUT, *, BN=256, use_reduce=False, topk=1, SBM=None, g2_bf16_lds=False, route_out_fp8=False, route_out_fp4=False, g2_defer_weight=0, g2_out_pitch_align=0, g2_scale_blk=8, g2_epi_lanes=None, emit_thunks=None, lds_ready=False, enable_bias=False, prefetched_ids=None, output_n_base=0, output_width=None, reduce_store_cache_modifier=None, write_limit=None):
    if SBM is None:
        SBM = BM
    EPI_LANES = _G2_EPI_LANES if g2_epi_lanes is None else int(g2_epi_lanes)
    EPI_ROWS = 256 // EPI_LANES
    M_REPS = BM // EPI_ROWS
    ROUTE_VEC = BN // EPI_LANES
    route_out_q = route_out_fp8 or route_out_fp4
    if const_expr(use_reduce and route_out_q):
        assert BM % EPI_ROWS == 0, (EPI_LANES, EPI_ROWS, BM)
        assert ROUTE_VEC % 4 == 0, (EPI_LANES, BN, ROUTE_VEC)
        assert not route_out_fp4 or ROUTE_VEC % 8 == 0, (EPI_LANES, BN, ROUTE_VEC)
        assert g2_scale_blk in (ROUTE_VEC, 2 * ROUTE_VEC, 4 * ROUTE_VEC), (EPI_LANES, ROUTE_VEC, g2_scale_blk)
    bf16_src = const_expr(bool(g2_bf16_lds) and bool(route_out_q))
    numAccN = BN // 4 // 16
    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16
    lds_base_fptr = lds_typed_ptr(lds_acc_base, _mxmoe_gemm_v2__T.f32)
    lds_base_bf16 = lds_typed_ptr(lds_acc_base, _mxmoe_gemm_v2__T.bf16, align=2) if const_expr(g2_bf16_lds) else None
    tx_i32 = fx.Int32(gpu.thread_id('x'))
    m_lane = tx_i32 // EPI_LANES
    n_lane = tx_i32 % EPI_LANES
    if reduce_store_cache_modifier is not None and (not use_reduce or route_out_q or enable_bias or g2_defer_weight):
        raise ValueError('custom BF16 store policies require unweighted reduce output')
    output_width = N_OUT if const_expr(output_width is None) else fx.Int32(output_width)
    val_width = _udiv(output_width, fx.Int32(2)) if const_expr(route_out_fp4) else output_width
    output_n_base = fx.Int32(output_n_base)
    store_vec = 8 if reduce_store_cache_modifier is not None else 2
    store_group_n = EPI_LANES * store_vec
    col_start = n_lane * store_vec
    wave_n = BN // 4

    def flat_buffer(arg, elem_ty, align):
        ptr = global_typed_ptr(arg, elem_ty, align=align)
        view = fx.Tensor(fx.make_view(ptr, fx.make_layout((1, 1), (1, 1))))
        return fx.rocdl.make_buffer_tensor(view, max_size=True)
    stids = flat_buffer(arg_stids, _mxmoe_gemm_v2__T.i32, 4)
    sweights = flat_buffer(arg_sweights, _mxmoe_gemm_v2__T.f32, 4)
    bias_f32 = None
    if const_expr(enable_bias):
        bias_f32 = flat_buffer(arg_bias, _mxmoe_gemm_v2__T.f32, 4)
    out_bf16 = flat_buffer(arg_out, _mxmoe_gemm_v2__T.bf16, 4)
    out_bf16_ptr = global_typed_ptr(arg_out, _mxmoe_gemm_v2__T.bf16, align=2)
    out_i8_ptr = global_typed_ptr(arg_out, _mxmoe_gemm_v2__T.i8, align=1)
    load_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Int32)
    load_f32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Float32)
    atomic_bf16x2 = fx.make_copy_atom(fx.rocdl.BufferAtomicPkAdd(BFloat16), BFloat16)
    reduce_bf16x8 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(reduce_store_cache_modifier), BFloat16) if reduce_store_cache_modifier is not None else None

    def load_scalar(atom, src, index, elem_ty):
        frag = fx.make_rmem_tensor(1, elem_ty)
        fx.copy(atom, src[None, index], frag)
        return frag.load()[0]

    def load_bias(col):
        return load_scalar(load_f32, bias_f32, expert_id * N_OUT + col, Float32)
    defer_w = bool(g2_defer_weight)
    packed = [] if const_expr(prefetched_ids is None) else prefetched_ids
    weight = []
    for mr in range_constexpr(M_REPS):
        sorted_pos = m_row + mr * EPI_ROWS + m_lane
        if const_expr(prefetched_ids is None):
            packed.append(load_scalar(load_i32, stids, sorted_pos, Int32))
        if const_expr(not defer_w):
            weight.append(load_scalar(load_f32, sweights, sorted_pos, Float32))
    if const_expr(not lds_ready):
        if const_expr(emit_thunks is None):
            gpu.barrier()
        if const_expr(g2_bf16_lds):

            def _write_i(i, only_j=None):
                row_base = fx.Int32(i * 16) + lane_div_16 * 4
                w_row = None if const_expr(defer_w) else [load_scalar(load_f32, sweights, m_row + row_base + v, Float32) for v in range_constexpr(4)]
                for J in range_constexpr(numAccN):
                    if const_expr(only_j is not None and J != only_j):
                        continue
                    col = wave * wave_n + J * 16 + lane_mod_16
                    vec = Vec(accm[i][J].load()) if const_expr(emit_thunks is not None) else Vec(accm[i][J])

                    def _scaled(v, vec=vec):
                        f = fx.Float32(vec[v])
                        return f if const_expr(defer_w) else f * fx.Float32(w_row[v])
                    for v0 in range_constexpr(0, 4, 2):
                        pk = Vec.from_elements([_scaled(v0), _scaled(v0 + 1)], Float32).to(BFloat16)
                        for h in range_constexpr(2):
                            lds_base_bf16[(row_base + v0 + h) * BN + col] = pk[h]
            if const_expr(emit_thunks is not None):
                for J in range_constexpr(numAccN):
                    emit_thunks.append(lambda J=J: [_write_i(i, J) for i in range_constexpr(BM // 16)])
            else:
                for i in range_constexpr(BM // 16):
                    _write_i(i)
        else:
            for i in range_constexpr(BM // 16):
                row_base = fx.Int32(i * 16) + lane_div_16 * 4
                for J in range_constexpr(numAccN):
                    col = wave * wave_n + J * 16 + lane_mod_16
                    vec = Vec(accm[i][J])
                    for v in range_constexpr(4):
                        idx = (row_base + v) * BN + col
                        lds_base_fptr[idx] = fx.Float32(vec[v])
        if const_expr(emit_thunks is not None):
            return
        gpu.barrier()

    def store_one_mr(mr):
        row_in_block = fx.Int32(mr * EPI_ROWS) + m_lane
        token_id = packed[mr] & fx.Int32(16777215)
        if const_expr(use_reduce):
            out_row = fx.Int64(token_id * fx.Int32(topk) + (packed[mr] >> fx.Int32(24)))
            if const_expr(route_out_q):
                row_pitch = val_width + _udiv(output_width, fx.Int32(g2_scale_blk))
                if const_expr(g2_out_pitch_align > 0):
                    al = fx.Int32(g2_out_pitch_align)
                    row_pitch = (row_pitch + al - fx.Int32(1)) // al * al
                row_base_addr = out_row * fx.Int64(row_pitch)
            else:
                row_base_addr = out_row * fx.Int64(output_width) + fx.Int64(n_block_idx * BN + col_start - output_n_base)
        else:
            out_row = token_id
            row_base_addr = out_row * N_OUT + n_block_idx * BN + col_start
        if const_expr(use_reduce and route_out_q):
            route_vec = ROUTE_VEC
            route_group_n = EPI_LANES * route_vec
            n_rg = (BN + route_group_n - 1) // route_group_n
            for rg in range_constexpr(n_rg):
                col_lane8 = rg * route_group_n + n_lane * fx.Int32(route_vec)

                def store_route_group(col_lane8, rg=rg):
                    global_col = n_block_idx * BN + col_lane8
                    output_col = global_col - output_n_base
                    bvals = []
                    vals = []
                    for q in range_constexpr(route_vec):
                        idx_q = row_in_block * BN + col_lane8 + fx.Int32(q)
                        if const_expr(bf16_src):
                            bval = lds_base_bf16[idx_q]
                            if const_expr(enable_bias):
                                bias_val = load_bias(global_col + q)
                                if const_expr(not defer_w):
                                    bias_val = bias_val * weight[mr]
                                bval = (fx.Float32(bval) + bias_val).to(BFloat16)
                            bvals.append(bval)
                        elif const_expr(g2_bf16_lds):
                            val = fx.Float32(lds_base_bf16[idx_q])
                            if const_expr(enable_bias):
                                bias_val = load_bias(global_col + q)
                                if const_expr(not defer_w):
                                    bias_val = bias_val * weight[mr]
                                val = val + bias_val
                            vals.append(val)
                        elif const_expr(defer_w):
                            val = fx.Float32(lds_base_fptr[idx_q])
                            if const_expr(enable_bias):
                                val = val + load_bias(global_col + q)
                            vals.append(val)
                        else:
                            val = fx.Float32(lds_base_fptr[idx_q])
                            if const_expr(enable_bias):
                                val = val + load_bias(global_col + q)
                            vals.append(val * weight[mr])
                    if const_expr(bf16_src):
                        msk = fx.full([2], 32767, Int16)
                        acc = None
                        for h in range_constexpr(route_vec // 2):
                            p = Vec.from_elements([bvals[2 * h], bvals[2 * h + 1]], BFloat16).bitcast(Int16) & msk
                            acc = p if h == 0 else Vec(_arith.maxui(_raw(acc), _raw(p)))
                        a0, a1 = (fx.Int32(acc[0]), fx.Int32(acc[1]))
                        amax_bits = (a0 > a1).select(a0, a1) << fx.Int32(16)
                    else:
                        local_max = _fabs_f32(vals[0])
                        for q in range_constexpr(1, route_vec):
                            local_max = local_max.maximumf(_fabs_f32(vals[q]))
                        amax_bits = fx.Int32(_raw(local_max).bitcast(_mxmoe_gemm_v2__T.i32))
                    if const_expr(g2_scale_blk == route_vec):
                        pass
                    elif const_expr(g2_scale_blk == 2 * route_vec):
                        amax_bits = _inline_dpp_pair_amax(amax_bits)
                    elif const_expr(g2_scale_blk == 4 * route_vec):
                        amax_bits = _inline_dpp_quad_amax(amax_bits)
                    ax_e = amax_bits >> fx.Int32(23) & fx.Int32(255)
                    e8m0 = ax_e - fx.Int32(_FP4_E8M0_SHIFT if const_expr(route_out_fp4) else _FP8_E8M0_SHIFT)
                    e8m0 = (e8m0 < fx.Int32(1)).select(fx.Int32(1), e8m0)
                    e8m0 = (amax_bits == fx.Int32(0)).select(fx.Int32(0), e8m0)
                    block_scale = (amax_bits == fx.Int32(0)).select(fx.Float32(1.0), fx.Float32(_raw(e8m0 << fx.Int32(23)).bitcast(_mxmoe_gemm_v2__T.f32)))
                    bs_raw = _raw(block_scale)
                    pk_ty = _mxmoe_gemm_v2__T.vec(2, _mxmoe_gemm_v2__T.i16)

                    def pk_seed():
                        return _raw(fx.full([2], 0, fx.Int16))
                    words = []
                    if const_expr(route_out_fp4):
                        for d in range_constexpr(route_vec // 8):
                            w = _raw(fx.Int32(0))
                            for h in range_constexpr(4):
                                e = 8 * d + 2 * h
                                if const_expr(bf16_src):
                                    src2 = Vec.from_elements([bvals[e], bvals[e + 1]], BFloat16)
                                    w = rocdl.cvt_scalef32_pk_fp4_bf16(_mxmoe_gemm_v2__T.i32, w, _raw(src2), bs_raw, h)
                                else:
                                    w = rocdl.cvt_scalef32_pk_fp4_f32(_mxmoe_gemm_v2__T.i32, w, _raw(vals[e]), _raw(vals[e + 1]), bs_raw, h)
                            words.append(Vec.from_elements([fx.Int32(w)], Int32))
                    for d in range_constexpr(0 if route_out_fp4 else route_vec // 4):
                        w = pk_seed()
                        for h in range_constexpr(2):
                            e = 4 * d + 2 * h
                            if const_expr(bf16_src):
                                src2 = Vec.from_elements([bvals[e], bvals[e + 1]], BFloat16)
                                w = rocdl.cvt_scalef32_pk_fp8_bf16(pk_ty, w, _raw(src2), bs_raw, h)
                            else:
                                w = rocdl.cvt_scalef32_pk_fp8_f32(pk_ty, w, _raw(vals[e]), _raw(vals[e + 1]), bs_raw, h)
                        words.append(w)
                    emit_stores(output_col, words, e8m0)

                def emit_stores(output_col, words, e8m0, rg=rg):
                    row_val_off = row_base_addr + fx.Int64(_udiv(output_col, fx.Int32(2)) if const_expr(route_out_fp4) else output_col)
                    for d in range_constexpr(len(words)):
                        fx.ptr_store(Vec(words[d]).bitcast(Int8), out_i8_ptr + (row_val_off + fx.Int64(4 * d)))
                    scale_off = row_base_addr + fx.Int64(val_width) + fx.Int64(_udiv(output_col, fx.Int32(g2_scale_blk)))
                    fx.ptr_store(e8m0.to(Int8), out_i8_ptr + scale_off)

                @flyc.jit
                def store_route_group_if_valid(col_lane8):
                    if col_lane8 < fx.Int32(BN):
                        store_route_group(col_lane8)
                store_route_group_if_valid(col_lane8)
        elif const_expr(reduce_store_cache_modifier is not None):
            for s in range_constexpr(BN // store_group_n):
                idx0 = row_in_block * BN + col_start + s * store_group_n
                if const_expr(g2_bf16_lds):
                    pk = Vec(lds_vec_load(lds_acc_base, idx0 * 2, Vec.make_type(store_vec, BFloat16), BFloat16, align=16))
                else:
                    values = Vec(lds_vec_load(lds_acc_base, idx0 * 4, Vec.make_type(store_vec, Float32), Float32, align=16))
                    pk = Vec.from_elements([fx.Float32(values[i]) * weight[mr] for i in range_constexpr(8)], Float32).to(BFloat16)
                out_off = row_base_addr + fx.Int64(s * store_group_n)
                out_frag = fx.make_rmem_tensor(store_vec, BFloat16)
                out_frag.store(pk)
                fx.copy(reduce_bf16x8, out_frag, out_bf16[None, out_off])
        else:
            for s in range_constexpr(BN // store_group_n):
                if const_expr(g2_bf16_lds):
                    pk = lds_pre[mr][s]
                    if const_expr(enable_bias):
                        bias_col = n_block_idx * BN + col_start + s * store_group_n
                        bias0 = load_bias(bias_col)
                        bias1 = load_bias(bias_col + 1)
                        if const_expr(not defer_w):
                            bias0 = bias0 * weight[mr]
                            bias1 = bias1 * weight[mr]
                        pk = Vec.from_elements([fx.Float32(pk[0]) + bias0, fx.Float32(pk[1]) + bias1], Float32).to(BFloat16)
                else:
                    v2 = lds_pre[mr][s]
                    v0 = fx.Float32(v2[0])
                    v1 = fx.Float32(v2[1])
                    if const_expr(enable_bias):
                        bias_col = n_block_idx * BN + col_start + s * store_group_n
                        v0 = v0 + load_bias(bias_col)
                        v1 = v1 + load_bias(bias_col + 1)
                    if const_expr(defer_w):
                        pk = Vec.from_elements([v0, v1], Float32).to(BFloat16)
                    else:
                        pk = Vec.from_elements([v0 * weight[mr], v1 * weight[mr]], Float32).to(BFloat16)
                out_frag = fx.make_rmem_tensor(store_vec, BFloat16)
                out_frag.store(pk)
                out_off = row_base_addr + fx.Int64(s * store_group_n)
                if const_expr(use_reduce):
                    fx.ptr_store(pk, out_bf16_ptr + out_off)
                else:
                    fx.copy(atomic_bf16x2, out_frag, out_bf16[None, out_off])

    def lds_pk_load(mr, s):
        idx0 = (fx.Int32(mr * EPI_ROWS) + m_lane) * BN + col_start + s * store_group_n
        if const_expr(g2_bf16_lds):
            return Vec(lds_vec_load(lds_acc_base, idx0 * 2, Vec.make_type(store_vec, BFloat16), BFloat16, align=4))
        return Vec(lds_vec_load(lds_acc_base, idx0 * 4, Vec.make_type(store_vec, Float32), Float32, align=8))
    lds_pre = None
    if const_expr(not (use_reduce and route_out_q) and reduce_store_cache_modifier is None):
        lds_pre = [[lds_pk_load(mr, s) for s in range_constexpr(BN // store_group_n)] for mr in range_constexpr(M_REPS)]
    if const_expr(prefetched_ids is not None or (use_reduce and route_out_q)):
        rocdl.s_waitcnt(vmcnt=0)
    for mr in range_constexpr(M_REPS):
        token_id = packed[mr] & fx.Int32(16777215)
        route_slot = packed[mr] >> fx.Int32(24)

        @flyc.jit
        def store_if_valid(token_id, route_slot, mr):
            token_limit = i32_M if const_expr(write_limit is None) else write_limit
            valid = token_id < token_limit
            if const_expr(use_reduce):
                valid = valid & (route_slot < fx.Int32(topk))
            if valid:
                store_one_mr(mr)
        store_if_valid(token_id, route_slot, mr)

def nonatomic_bf16_epilog(accm, arg_out, m_row, n_block_idx, wave, lane, N_OUT, BN, kMChunks, arg_bias=None, expert_id=None, enable_bias=False):
    numAccN = BN // 4 // 16
    row_base = m_row + lane // 16 * 4
    gn_base = n_block_idx * BN + wave * (BN // 4) + lane % 16
    out_ptr = global_typed_ptr(arg_out, _mxmoe_gemm_v2__T.bf16, align=2) + (fx.Int64(row_base) * fx.Int64(N_OUT) + fx.Int64(gn_base))
    bias = None
    if const_expr(enable_bias):
        bias_ptr = global_typed_ptr(arg_bias, _mxmoe_gemm_v2__T.f32) + (fx.Int64(expert_id) * fx.Int64(N_OUT) + fx.Int64(gn_base))
        bias = [fx.Float32(bias_ptr[fx.Int32(J * 16)]) for J in range_constexpr(numAccN)]
    for i in range_constexpr(kMChunks):
        for J in range_constexpr(numAccN):
            vec = Vec(accm[i][J])
            for v in range_constexpr(4):
                val = vec[v]
                if const_expr(enable_bias):
                    val = fx.Float32(val) + bias[J]
                bf = Vec.from_elements([val], Float32).to(BFloat16)
                out_ptr[fx.Int32(i * 16 + v) * N_OUT + J * 16] = bf[0]
SCATTER_PAIR_PAD_DW = 8

def scatter_lds_pairs_bytes(BM, BN):
    """LDS bytes of the row-pair staged [BM, BN] bf16 C tile."""
    return BM // 2 * (BN + SCATTER_PAIR_PAD_DW) * 4

def nonatomic_bf16_epilog_lds_pairs(accm, lds_c_base_i32, arg_out, m_row, n_block_idx, wave, lane, N_OUT, BM, BN, kMChunks):
    """Scatter epilogue for bf16 rows that writes C through LDS (``_ldspa``).

    Each dword in LDS holds the bf16 values of rows 2rp and 2rp+1 of one column.
    Each thread then reads 8 columns of one row pair and writes two 16-byte
    non-temporal row chunks, in place of 2-byte stores per element.
    """
    numAccN = BN // 4 // 16
    pitch_dw = BN + SCATTER_PAIR_PAD_DW
    c_i32 = lds_typed_ptr(lds_c_base_i32, _mxmoe_gemm_v2__T.i32, align=4)
    rp_base = lane // 16 * 2
    col_base = wave * (BN // 4) + lane % 16
    for i in range_constexpr(kMChunks):
        for J in range_constexpr(numAccN):
            vec = Vec(accm[i][J])
            for h in range_constexpr(2):
                pk = Vec.from_elements([vec[2 * h], vec[2 * h + 1]], Float32).to(BFloat16)
                c_i32[(rp_base + fx.Int32(i * 8 + h)) * pitch_dw + col_base + J * 16] = pk.bitcast(Int32)[0]
    gpu.barrier()
    lanes_per_rp = BN // 8
    rp_per_pass = 256 // lanes_per_rp
    tx = fx.Int32(gpu.thread_id('x'))
    rp_in = tx // lanes_per_rp
    c8 = tx % lanes_per_rp * 8
    tile_addr = fx.Int64(arg_out) + (fx.Int64(m_row) * fx.Int64(N_OUT) + fx.Int64(n_block_idx * BN)) * fx.Int64(2)
    out_tile = flat_buffer_view(tile_addr, None, _mxmoe_gemm_v2__T.bf16, align=16, elem_bytes=2, fold=False)
    st_nt = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), BFloat16)
    m_lo = fx.Int32(65535)
    m_hi = fx.Int32(-65536)
    for p in range_constexpr(BM // 2 // rp_per_pass):
        rp = rp_in + fx.Int32(p * rp_per_pass)
        base_b = (rp * pitch_dw + c8) * 4
        d = []
        for q in range_constexpr(2):
            v = Vec(lds_vec_load(lds_c_base_i32, base_b + q * 16, Vec.make_type(4, Int32), Int32, align=16))
            d.extend([v[j] for j in range_constexpr(4)])
        even = [d[2 * j] & m_lo | d[2 * j + 1] << fx.Int32(16) for j in range_constexpr(4)]
        odd = [fx.Int32(fx.Uint32(d[2 * j]) >> fx.Uint32(16)) | d[2 * j + 1] & m_hi for j in range_constexpr(4)]
        for r_off, words in ((0, even), (1, odd)):
            row = rp * fx.Int32(2) + fx.Int32(r_off)
            frag = fx.make_rmem_tensor(8, BFloat16)
            frag.store(Vec.from_elements(words, Int32).bitcast(BFloat16))
            fx.copy(st_nt, frag, out_tile[None, row * N_OUT + c8])

def nonatomic_mxfp4_epilog(lds_acc_base, accm, arg_out_q, arg_out_scale, m_row, n_block_idx, wave, lane, N_OUT, BN, kMChunks):
    """Scatter epilog with MXFP4 output: q [max_sorted, N/2] + e8m0 [max_sorted, N/32], unweighted.

    fp32 C is staged through LDS (aliases the A slots) so each lane reads 8 contiguous
    columns; a lane quad owns one 32-column scale block.
    """
    assert BN % 128 == 0, f'mxfp4 scatter epilog needs BN % 128 == 0, got {BN}'
    numAccN = BN // 4 // 16
    wave_n = BN // 4
    lds_base_fptr = lds_typed_ptr(lds_acc_base, _mxmoe_gemm_v2__T.f32)
    gpu.barrier()
    for i in range_constexpr(kMChunks):
        row_base = fx.Int32(i * 16) + lane // 16 * 4
        for J in range_constexpr(numAccN):
            col = wave * wave_n + J * 16 + lane % 16
            vec = Vec(accm[i][J])
            for v in range_constexpr(4):
                lds_base_fptr[(row_base + v) * BN + col] = fx.Float32(vec[v])
    gpu.barrier()
    NBLK = BN // 32
    tx_i32 = fx.Int32(gpu.thread_id('x'))
    m_lane = tx_i32 // 16
    n_lane = tx_i32 % 16
    wave_grp = n_lane // 4
    kk = n_lane % 4
    out_q = flat_buffer_view(arg_out_q, None, _mxmoe_gemm_v2__T.i32, align=4, elem_bytes=4, fold=False)
    store_q_nt = fx.make_copy_atom(fx.rocdl.BufferCopy32b(2), Int32)
    out_scale_ptr = global_typed_ptr(arg_out_scale, _mxmoe_gemm_v2__T.i8, align=1)
    q_row0 = fx.Int64(m_row + m_lane) * fx.Int64(_udiv(N_OUT, fx.Int32(8)))
    s_row0 = fx.Int64(m_row + m_lane) * fx.Int64(_udiv(N_OUT, fx.Int32(32)))
    blocks = [(mr, half) for mr in range(kMChunks) for half in range(NBLK // 4)]

    def issue_load(mr, half):
        group = wave_grp + half * 4
        col0 = group * 32 + kk * 8
        idx = (fx.Int32(mr * 16) + m_lane) * BN + col0
        v0 = Vec(lds_vec_load(lds_acc_base, idx * 4, _mxmoe_gemm_v2__T.vec(4, _mxmoe_gemm_v2__T.f32), _mxmoe_gemm_v2__T.f32, align=16))
        v1 = Vec(lds_vec_load(lds_acc_base, (idx + 4) * 4, _mxmoe_gemm_v2__T.vec(4, _mxmoe_gemm_v2__T.f32), _mxmoe_gemm_v2__T.f32, align=16))
        return ([fx.Float32(v0[e]) for e in range(4)] + [fx.Float32(v1[e]) for e in range(4)], group, col0)
    r_next = issue_load(*blocks[0])
    for bi in range_constexpr(len(blocks)):
        mr, _half = blocks[bi]
        r, group, col0 = r_next
        if const_expr(bi + 1 < len(blocks)):
            r_next = issue_load(*blocks[bi + 1])
        local_max = _fabs_f32(r[0])
        for e in range_constexpr(1, 8):
            local_max = local_max.maximumf(_fabs_f32(r[e]))
        amax_bits = _inline_dpp_quad_amax(fx.Int32(_raw(local_max).bitcast(_mxmoe_gemm_v2__T.i32)))
        e8m0, qscale = _e8m0_from_amax(amax_bits.bitcast(Float32))
        packed = _raw(fx.Int32(0))
        for h in range_constexpr(4):
            packed = rocdl.cvt_scalef32_pk_fp4_f32(_mxmoe_gemm_v2__T.i32, packed, _raw(r[2 * h]), _raw(r[2 * h + 1]), _raw(qscale), h)
        global_col = n_block_idx * BN + col0
        q_idx = q_row0 + fx.Int64(mr * 16) * fx.Int64(_udiv(N_OUT, fx.Int32(8))) + fx.Int64(global_col // 8)
        q_frag = fx.make_rmem_tensor(1, Int32)
        q_frag.store(Vec.from_elements([packed], Int32))
        fx.copy(store_q_nt, q_frag, out_q[None, q_idx])
        s_off = s_row0 + fx.Int64(mr * 16) * fx.Int64(_udiv(N_OUT, fx.Int32(32))) + fx.Int64(n_block_idx * NBLK + group)

        @flyc.jit
        def store_scale_if_leader(kk, e8m0, s_off):
            if kk == fx.Int32(0):
                fx.ptr_store(e8m0.to(Int8), out_scale_ptr + s_off)
        store_scale_if_leader(kk, e8m0, s_off)

# ---- inlined: mxmoe_dispatcher ----
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int8, T as _mxmoe_dispatcher__T

def _norm_sbm(SBM, BM):
    """Resolve SBM (sort_block_m): None -> SBM==BM."""
    return BM if SBM is None else SBM

def _active_m_blocks_upper_bound(M_logical, topk, NE, BM, SBM):
    """Host-side upper bound for non-persistent GEMM2 M tiles."""
    routes = M_logical * topk
    active_experts = min(routes, NE)
    sort_blocks = (routes + active_experts * (SBM - 1) + SBM - 1) // SBM
    return sort_blocks * (SBM // BM)

def _validate_v2_gemm2_dtypes(a_dtype: str, b_dtype: str) -> None:
    if (a_dtype, b_dtype) not in {('fp4', 'fp4'), ('fp8', 'fp4'), ('fp8', 'fp8')}:
        raise AssertionError(f'unsupported v2 GEMM2 dtype pair {(a_dtype, b_dtype)!r}')

def _spart_output_tile_index(block_1d_id, M0, N0, group_num, m01, nmajor=False):
    """ck_tile GemmSpatiallyLocalTilePartitioner::GetOutputTileIndex: 1D block id -> spatially-local (m_block_idx, n_block_idx). block_1d_id/M0 runtime; N0/group_num/m01 compile-time."""
    gn = fx.Int32(group_num)
    n0 = fx.Int32(N0)
    m01c = fx.Int32(m01)
    mn = M0 * n0
    group_size = _udiv(mn + gn - fx.Int32(1), gn)
    big_group_num = gn - (group_size * gn - mn)
    group_id_y = _udiv(block_1d_id, gn)
    group_id_x = block_1d_id - group_id_y * gn
    remap_a = group_id_x * group_size + group_id_y
    remap_b = group_id_x * group_size + big_group_num - group_id_x + group_id_y
    remap = (group_id_x <= big_group_num).select(remap_a, remap_b)
    if nmajor:
        if m01 != 1:
            raise AssertionError('nmajor requires m01==1')
        idx_N0 = _udiv(remap, M0)
        return (remap - idx_N0 * M0, idx_N0)
    idx_M0 = _udiv(remap, n0)
    idx_N0 = remap - idx_M0 * n0
    M0_tmp = _udiv(M0, m01c)
    M0_mod = M0 - M0_tmp * m01c
    M01_adapt = (idx_M0 < M0 - M0_mod).select(m01c, M0_mod)
    idx_M00 = _udiv(idx_M0, m01c)
    idx_M01 = idx_M0 - idx_M00 * m01c
    idx_local = idx_N0 + idx_M01 * n0
    N_out = _udiv(idx_local, M01_adapt)
    loc_mod = idx_local - N_out * M01_adapt
    m_block_idx = loc_mod + idx_M00 * m01c
    n_block_idx = N_out
    return (m_block_idx, n_block_idx)

def _flat_persistent_tile(pid, bound):
    nxcd = fx.Int32(8)
    xc = fx.Int32(fx.Uint32(pid) % fx.Uint32(nxcd))
    xr = fx.Int32(fx.Uint32(bound) % fx.Uint32(nxcd))
    return xc * _udiv(bound, nxcd) + fx.min(xc, xr) + _udiv(pid, nxcd)

def _pick_epi_lanes(BM, BN, route_out_fp8, g2_scale_blk, nthreads=256):
    if not route_out_fp8:
        return None
    order = (32, 16, 8) if BN >= 512 else (16, 8, 32)
    for lanes in order:
        epi_rows = nthreads // lanes
        route_vec = BN // lanes
        if BM % epi_rows or BN % lanes or route_vec % 4:
            continue
        if g2_scale_blk in (route_vec, 2 * route_vec, 4 * route_vec):
            return lanes
    return None

def compile_gemm2_a4w4_port(BM=32, BN=256, BK=256, use_nt=False, HIDDEN_MAX=8192, epilog='atomic', INTER_MAX=8192, a_dtype='fp4', b_dtype='fp4', topk=1, SBM=None, persist=False, cu_num=0, g2_bhoist=None, g2_ascale_pf=None, g2_spart=None, g2_bf16_lds=None, out_dtype='bf16', enable_bias=False, g2_prefetch_ids=False, _composition=None, _reduce_store_cache_modifier=None, _input_row_resolver=None, _output_n_range=None, use_valid_token_count=False, g2_scatter_lds_pairs=False):
    """Compile gemm2 a4w4 down-proj; epilog 'atomic' (weighted atomic-fadd) or 'reduce' (store into out[token_id*topk+slot]). INTER_MAX must equal the runtime inter_dim (unrolled K-loop); SBM None -> SBM==BM byte-identical."""
    SBM = _norm_sbm(SBM, BM)
    if BM not in (16, 32, 64, 128) or epilog not in ('atomic', 'reduce', 'scatter'):
        raise AssertionError(f"mxfp4_moe_gemm2 supports only (BM in {{16,32,64,128}}, epilog in {{'atomic','reduce','scatter'}}); got (BM={BM}, epilog={epilog})")
    if BN not in (128, 256, 512) or BK not in (128, 256):
        raise AssertionError(f'mxfp4_moe_gemm2 supports only (BN in {{128,256,512}}, BK in {{128,256}}); got (BN={BN}, BK={BK})')
    if SBM % BM != 0:
        raise AssertionError(f'SBM ({SBM}) must be a multiple of BM ({BM})')
    if _composition is None and _input_row_resolver is not None:
        raise ValueError('an input row resolver requires a composition')
    if _reduce_store_cache_modifier is not None and _composition is None:
        raise ValueError('a custom reduce-store cache policy requires a composition')
    use_reduce = epilog == 'reduce'
    use_scatter = epilog == 'scatter'
    if use_scatter and BM != 128:
        raise AssertionError(f"epilog='scatter' supports only BM=128 (got BM={BM})")
    if use_scatter and _composition is not None:
        raise ValueError("epilog='scatter' does not support a composition")
    use_valid_token_count = bool(use_valid_token_count and epilog == 'atomic' and (_composition is None))
    out_dtype = str(out_dtype).strip().lower()
    if out_dtype not in ('bf16', 'fp8', 'fp4'):
        raise AssertionError(f"out_dtype must be 'bf16', 'fp8' or 'fp4', got {out_dtype!r}")
    route_out_fp8 = out_dtype == 'fp8'
    if route_out_fp8 and (not use_reduce):
        raise AssertionError("out_dtype='fp8' is supported only with epilog='reduce'")
    scatter_out_fp4 = out_dtype == 'fp4' and use_scatter
    route_out_fp4 = out_dtype == 'fp4' and use_reduce
    if out_dtype == 'fp4' and (not (use_scatter or use_reduce)):
        raise AssertionError("out_dtype='fp4' requires epilog='scatter' or 'reduce'")
    if scatter_out_fp4 and BN not in (128, 256):
        raise AssertionError(f"out_dtype='fp4' supports only BN in (128, 256), got {BN}")
    compact_route = _output_n_range is not None
    if compact_route:
        if not route_out_fp8:
            raise ValueError('weighted compact routes require FP8 reduce output')
        g2_defer_weight = False
        g2_out_pitch_align = 0
        g2_scale_blk = 8
    elif route_out_fp8 or route_out_fp4:
        FP8OUT_PITCH_ALIGN = FP8OUT_PITCH_ALIGN
        FP8OUT_SCALE_BLK = FP8OUT_SCALE_BLK
        g2_defer_weight = True
        g2_out_pitch_align = FP8OUT_PITCH_ALIGN
        g2_scale_blk = FP8OUT_SCALE_BLK
    else:
        g2_defer_weight = False
        g2_out_pitch_align = 0
        g2_scale_blk = 8
    if g2_bhoist is None:
        g2_bhoist = '1' == '1'
    g2_bhoist = bool(g2_bhoist)
    if g2_ascale_pf is None:
        g2_ascale_pf = '1' == '1'
    g2_ascale_pf = bool(g2_ascale_pf)
    if g2_spart is None:
        g2_spart = int('402')
    g2_spart = int(g2_spart)
    g2_group_num = g2_spart // 100 if g2_spart > 0 else 0
    g2_m01 = g2_spart % 100 if g2_spart > 0 else 0
    if g2_spart > 0 and (g2_group_num < 1 or g2_m01 < 1):
        raise AssertionError(f'g2_spart={g2_spart} must encode GroupNum>=1,M01>=1 as GroupNum*100+M01 (e.g. 402)')
    _validate_v2_gemm2_dtypes(a_dtype, b_dtype)
    assert INTER_MAX % BK == 0, f'INTER_MAX must be a multiple of {BK}, got {INTER_MAX}'
    is_f8 = a_dtype == 'fp8'
    if g2_bf16_lds is None:
        g2_bf16_lds = '1' == '1'
    g2_bf16_lds = bool(g2_bf16_lds)
    g2_prefetch_ids = bool(g2_prefetch_ids and g2_bf16_lds)
    KH_TILE_A = BK // (1 if is_f8 else 2)
    slot_bytes = BM * KH_TILE_A
    if use_scatter:
        aStages = 3
        c_lds_bytes = BM * BN * 4 if scatter_out_fp4 else 0
    else:
        c_lds_bytes = BM * BN * (2 if g2_bf16_lds else 4)
        aStages = 3 if not g2_bf16_lds or 3 * slot_bytes <= c_lds_bytes else 2
    a_slot_alias = aStages <= kStages
    lds_bytes = max(c_lds_bytes, aStages * slot_bytes)
    g2_scatter_lds_pairs = bool(g2_scatter_lds_pairs)
    if g2_scatter_lds_pairs:
        if not use_scatter or scatter_out_fp4 or enable_bias:
            raise AssertionError("g2_scatter_lds_pairs (_ldspa) needs epilog='scatter', bf16 output and no bias")
        lds_bytes = max(lds_bytes, scatter_lds_pairs_bytes(BM, BN))
    K_TILES_RT_MAX = INTER_MAX // BK
    g2_apre = aStages >= K_TILES_RT_MAX
    a_preload = min(aStages, K_TILES_RT_MAX) if g2_apre else kStages
    assert HIDDEN_MAX % BN == 0, f'HIDDEN_MAX must be a multiple of {BN}, got {HIDDEN_MAX}'
    if _output_n_range is None:
        output_n_base = 0
        output_width = None
        output_range_tag = ''
    else:
        output_n_base, output_n_end = _output_n_range
        if output_n_base < 0 or output_n_end > HIDDEN_MAX or output_n_base >= output_n_end or output_n_base % BN or output_n_end % BN:
            raise ValueError(f'invalid output N range {_output_n_range} for HIDDEN_MAX={HIDDEN_MAX}, BN={BN}')
        if _composition is None:
            raise ValueError('output N range requires a composition')
        output_width = output_n_end - output_n_base
        output_range_tag = f'_nr{output_n_base}x{output_n_end}'
    atag = '_a8' if is_f8 else ''
    btag = '_w8' if b_dtype == 'fp8' else ''
    if use_scatter:
        etag = 'scatter'
    elif use_reduce:
        etag = f'reduce_tk{topk}'
    else:
        etag = 'atomic'
    sbm_tag = '' if SBM == BM else f'_sbm{SBM}'
    shared_scale_tag = '_shared_scale' if BM < 32 and SBM != BM else ''
    persist_flat = use_scatter
    persist = bool(persist or persist_flat)
    if persist and cu_num <= 0:
        raise AssertionError(f'persist=True requires cu_num>0, got {cu_num}')
    if persist and is_f8 and (not persist_flat):
        raise AssertionError("a8w4/fp8-A gemm2 persist is not supported (known-broken F2 path: cos=0 at large M). Use persist only with a_dtype='fp4', or run a8w4 with persist=False.")
    if persist_flat:
        persist_tag = f'_pflat_cu{cu_num}'
    elif persist:
        persist_tag = f'_persist_cu{cu_num}'
    else:
        persist_tag = ''
    bh_tag = '_bhoist' if g2_bhoist else ''
    apf_tag = '_apf' if g2_ascale_pf else ''
    spart_tag = f'_spart{g2_group_num}x{g2_m01}' if g2_spart > 0 else ''
    bf16lds_tag = '_bf16lds' if g2_bf16_lds else ''
    noil_tag = '_noil' if g2_bf16_lds and compact_route else ''
    dw_tag = '_dw' if g2_defer_weight else ''
    pitch_tag = f'_pa{g2_out_pitch_align}' if (route_out_fp8 or route_out_fp4) and g2_out_pitch_align else ''
    sblk_tag = f'_sblk{g2_scale_blk}' if (route_out_fp8 or route_out_fp4) and g2_scale_blk != 8 else ''
    out_tag = '_fp8out' if route_out_fp8 else '_f4out' if out_dtype == 'fp4' else ''
    compact_tag = '_weighted_compact_s8' if compact_route else ''
    route_guard_tag = '_routeguard' if use_reduce else ''
    valid_tokens_tag = '_valid_tokens' if use_valid_token_count else ''
    tile_tag = '' if (BN, BK) == (256, 256) else f'_bn{BN}_bk{BK}'
    bias_tag = '_bias' if enable_bias else ''
    ldspa_tag = '_ldspa' if g2_scatter_lds_pairs else ''
    g2_epi_lanes = _pick_epi_lanes(BM, BN, route_out_fp8 or route_out_fp4, g2_scale_blk)
    tag = f'hmax{HIDDEN_MAX}_imax{INTER_MAX}_bm{BM}{tile_tag}{('_nt' if use_nt else '')}_{etag}{atag}{btag}{sbm_tag}{shared_scale_tag}{persist_tag}{bh_tag}{apf_tag}{spart_tag}{bf16lds_tag}{noil_tag}{dw_tag}{pitch_tag}{sblk_tag}{out_tag}{compact_tag}{bias_tag}{output_range_tag}{ldspa_tag}_v2_biasabi7{route_guard_tag}'
    name = f'gemm2_a4w4_port_{tag}{valid_tokens_tag}' + ('_idpf' if g2_prefetch_ids else '')

    @fx.struct
    class SharedStorage:
        buf: fx.Array[Int8, lds_bytes, 16]

    def resolve_input_rows(arg_stids, i32_M, m_row, wave, lane):
        lanes_per_row = KH_TILE_A // 16
        rows_per_call = 64 // lanes_per_row
        rows_per_wave = BM // 4
        if rows_per_wave < rows_per_call:
            gather_base_row = wave % fx.Int32(BM // rows_per_call) * rows_per_call
            n_row_groups = 1
        else:
            gather_base_row = wave * rows_per_wave
            n_row_groups = rows_per_wave // rows_per_call
        lane_row = lane // lanes_per_row
        rows = []
        for g in range_constexpr(n_row_groups):
            local_row = gather_base_row + g * rows_per_call + lane_row
            packed = global_typed_ptr(arg_stids, _mxmoe_dispatcher__T.i32)[m_row + local_row]
            rows.append(_input_row_resolver(packed, i32_M))
        return rows

    @flyc.jit
    def _gemm2_kernel_body(arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_cumsum, arg_stids, arg_sweights, arg_bias, arg_out, arg_out_scale, bx_i32, lane, wave, i32_M, i32_max_m_blocks, i32_inter, i32_hidden, i32_grid_blocks, lds, mn_idx=None, resolved_input_rows=()):
        if const_expr(use_scatter):
            i32_inter = fx.Int32(INTER_MAX)
            i32_hidden = fx.Int32(HIDDEN_MAX)
        num_n_blocks = _udiv(i32_hidden, BN)
        k_bytes = _udiv(i32_inter, 1 if is_f8 else 2)
        aq_rows = fx.Int64(i32_M) * fx.Int64(topk) if len(resolved_input_rows) > 0 else fx.Int64(i32_max_m_blocks) * fx.Int64(BM)
        aq_num = aq_rows * fx.Int64(k_bytes)
        lds_base_i32 = fx.Int32(fx.ptrtoint(lds.buf.ptr))

        def issue_all_a_loads(m_row0):
            for slot in range_constexpr(a_preload):
                issue_a_load_lds_dt(arg_aq, aq_num, lds_base_i32, slot, slot, m_row0, wave, lane, is_f8, KH_TILE_A, k_bytes, BM=BM, resolved_rows=resolved_input_rows)
        write_limit = i32_M
        if const_expr(use_valid_token_count):
            valid_tokens = global_typed_ptr(arg_cumsum, _mxmoe_dispatcher__T.i32)[1]
            write_limit = (valid_tokens < i32_M).select(valid_tokens, i32_M)

        def run_unit(unit_bx, mn_idx=None):
            gemm2_body_v2(lds_base_i32, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_stids, arg_sweights, arg_bias, i32_M, i32_max_m_blocks, arg_out, unit_bx, lane, wave, arg_aq, i32_inter, i32_hidden, BM=BM, BN=BN, BK=BK, use_nt=use_nt, INTER_MAX=INTER_MAX, aStages=aStages, a_slot_alias=a_slot_alias, a_dtype=a_dtype, b_dtype=b_dtype, use_reduce=use_reduce, topk=topk, SBM=SBM, g2_bhoist=g2_bhoist, g2_ascale_pf=g2_ascale_pf, g2_bf16_lds=g2_bf16_lds, g2_defer_weight=g2_defer_weight, g2_out_pitch_align=g2_out_pitch_align, g2_scale_blk=g2_scale_blk, route_out_fp8=route_out_fp8, route_out_fp4=route_out_fp4, g2_epi_lanes=g2_epi_lanes, g2_apre=g2_apre, enable_bias=enable_bias, nonatomic=use_scatter, scatter_out_fp4=scatter_out_fp4, scatter_lds_pairs=g2_scatter_lds_pairs, arg_out_scale=arg_out_scale, g2_prefetch_ids=g2_prefetch_ids, mn_idx=mn_idx, reduce_store_cache_modifier=_reduce_store_cache_modifier, resolved_input_rows=resolved_input_rows, output_n_base=output_n_base, output_width=output_width, write_limit=write_limit)
        if const_expr(mn_idx is not None):
            issue_all_a_loads(mn_idx[0] * fx.Int32(BM))
            rocdl.sched_barrier(0)
            run_unit(fx.Int32(0), mn_idx=mn_idx)
        elif const_expr(persist_flat):
            cumsum0 = global_typed_ptr(arg_cumsum, _mxmoe_dispatcher__T.i32)[0]
            bound = _udiv(cumsum0, BM) * num_n_blocks
            grid_nb = fx.Int32(gpu.grid_dim.x)
            if bx_i32 < bound:
                unit_bx = _flat_persistent_tile(bx_i32, bound)
                issue_all_a_loads(_udiv(unit_bx, num_n_blocks) * fx.Int32(BM))
                rocdl.sched_barrier(0)
                run_unit(unit_bx)
            for iv in range(bx_i32 + grid_nb, bound, gpu.grid_dim.x):
                gpu.barrier()
                unit_bx = _flat_persistent_tile(fx.Int32(iv), bound)
                issue_all_a_loads(_udiv(unit_bx, num_n_blocks) * fx.Int32(BM))
                rocdl.sched_barrier(0)
                run_unit(unit_bx)
        elif const_expr(not persist and g2_spart <= 0):
            issue_all_a_loads(_udiv(bx_i32, num_n_blocks) * fx.Int32(BM))
            rocdl.sched_barrier(0)
            cumsum0 = global_typed_ptr(arg_cumsum, _mxmoe_dispatcher__T.i32)[0]
            total_m_blocks = _udiv(cumsum0, BM)
            bound = total_m_blocks * fx.Int32(num_n_blocks)
            if fx.Int32(bx_i32) < bound:
                run_unit(bx_i32)
        elif const_expr(not persist):
            cumsum0 = global_typed_ptr(arg_cumsum, _mxmoe_dispatcher__T.i32)[0]
            total_m_blocks = _udiv(cumsum0, BM)
            bound = total_m_blocks * fx.Int32(num_n_blocks)
            if fx.Int32(bx_i32) < bound:
                m_block_idx, n_block_idx = _spart_output_tile_index(bx_i32, total_m_blocks, num_n_blocks, g2_group_num, g2_m01)
                unit_bx = m_block_idx * fx.Int32(num_n_blocks) + n_block_idx
                issue_all_a_loads(m_block_idx * fx.Int32(BM))
                rocdl.sched_barrier(0)
                run_unit(unit_bx, mn_idx=(m_block_idx, n_block_idx))
        else:
            m_tile0 = _udiv(bx_i32, num_n_blocks)
            n_block = bx_i32 - m_tile0 * fx.Int32(num_n_blocks)
            c_stride = fx.Int32(cu_num)
            cumsum0 = global_typed_ptr(arg_cumsum, _mxmoe_dispatcher__T.i32)[0]
            total_m_blocks = _udiv(cumsum0, BM)
            diff = total_m_blocks - m_tile0
            rem = (diff > fx.Int32(0)).select(diff, fx.Int32(0))
            n_iters = _udiv(rem + c_stride - fx.Int32(1), c_stride)
            for _it in range(fx.Int32(0), n_iters, fx.Int32(1)):
                m_block = m_tile0 + fx.Int32(_it) * c_stride
                unit_bx = m_block * fx.Int32(num_n_blocks) + n_block
                gpu.barrier()
                issue_all_a_loads(m_block * fx.Int32(BM))
                rocdl.sched_barrier(0)
                if fx.Int32(m_block) < total_m_blocks:
                    run_unit(unit_bx)

    @flyc.jit
    def _gemm2_tile(arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_stids, arg_sweights, arg_bias, arg_out, m_block_idx, n_block_idx, lane, wave, i32_M, i32_max_m_blocks, i32_inter, i32_hidden, lds):
        m_row = m_block_idx * fx.Int32(BM)
        resolved_rows = () if _input_row_resolver is None else resolve_input_rows(arg_stids, i32_M, m_row, wave, lane)
        _gemm2_kernel_body(arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_stids, arg_stids, arg_sweights, arg_bias, arg_out, arg_out, fx.Int32(0), lane, wave, i32_M, i32_max_m_blocks, i32_inter, i32_hidden, fx.Int32(0), lds, mn_idx=(m_block_idx, n_block_idx), resolved_input_rows=resolved_rows)
    if _composition is not None:
        launch_gemm2 = _composition(module_name=name, emit_gemm2_tile=_gemm2_tile, shared_storage=SharedStorage)
        if BM == 16:
            launch_gemm2.compile_hints['llvm_options'] = {'enable-post-misched': False}
        return launch_gemm2

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def gemm2_kernel(arg_aq: fx.Int64, arg_ascale: fx.Int64, arg_bq: fx.Int64, arg_bscale: fx.Int64, arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_stids: fx.Int64, arg_sweights: fx.Int64, arg_bias: fx.Int64, i32_M: fx.Int32, i32_max_m_blocks: fx.Int32, i32_inter: fx.Int32, i32_hidden: fx.Int32, arg_out: fx.Int64, arg_out_scale: fx.Int64, i32_grid_blocks: fx.Int32):
        tx = gpu.thread_id('x')
        bx = gpu.block_id('x')
        tx_i32 = fx.Int32(tx)
        bx_i32 = fx.Int32(bx)
        lane = tx_i32 % 64
        wave = rocdl.readfirstlane(_mxmoe_dispatcher__T.i32, tx_i32 // 64)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        _gemm2_kernel_body(arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_cumsum, arg_stids, arg_sweights, arg_bias, arg_out, arg_out_scale, bx_i32, lane, wave, i32_M, i32_max_m_blocks, i32_inter, i32_hidden, i32_grid_blocks, lds)

    @flyc.jit
    def launch_gemm2(arg_aq: fx.Int64, arg_ascale: fx.Int64, arg_bq: fx.Int64, arg_bscale: fx.Int64, arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_stids: fx.Int64, arg_sweights: fx.Int64, arg_bias: fx.Int64, i32_M: fx.Int32, i32_max_m_blocks: fx.Int32, i32_grid_blocks: fx.Int32, i32_inter: fx.Int32, i32_hidden: fx.Int32, arg_out: fx.Int64, arg_out_scale: fx.Int64, stream: fx.Stream):
        num_n_blocks = fx.Int32(fx.Uint32(i32_hidden) // fx.Uint32(BN))
        if const_expr(persist_flat):
            total_work = i32_max_m_blocks * num_n_blocks
            grid_x = (total_work > fx.Int32(4 * cu_num)).select(fx.Int32(cu_num), total_work)
        else:
            grid_x = i32_grid_blocks * num_n_blocks
        gemm2_kernel(arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_cumsum, arg_stids, arg_sweights, arg_bias, i32_M, i32_max_m_blocks, i32_inter, i32_hidden, arg_out, arg_out_scale, i32_grid_blocks).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)
    return launch_gemm2
G2_CACHE = {}

def get_g2(BM, BN, BK, use_nt, HIDDEN_MAX, epilog, INTER_MAX, a_dtype, b_dtype='fp4', topk=1, SBM=None, persist=False, cu_num=0, out_dtype='bf16', g2_bf16_lds=None, g2_spart=None, enable_bias=False, g2_prefetch_ids=False, use_valid_token_count=False, g2_scatter_lds_pairs=False):
    SBM = _norm_sbm(SBM, BM)
    out_dtype = str(out_dtype).strip().lower()
    topk_key = topk if epilog == 'reduce' else 1
    persist = bool(persist or epilog == 'scatter')
    use_valid_token_count = bool(use_valid_token_count and epilog == 'atomic')
    cu_key = cu_num if persist else 0
    g2_bhoist = '1' == '1'
    g2_ascale_pf = '1' == '1'
    if g2_spart is None:
        g2_spart = int('402')
    g2_spart = int(g2_spart)
    if g2_bf16_lds is None:
        g2_bf16_lds = '1' == '1'
    g2_bf16_lds = bool(g2_bf16_lds)
    key = (BM, BN, BK, use_nt, HIDDEN_MAX, epilog, INTER_MAX, a_dtype, b_dtype, topk_key, SBM, persist, cu_key, g2_bhoist, g2_ascale_pf, g2_spart, g2_bf16_lds, out_dtype, enable_bias, g2_prefetch_ids, use_valid_token_count, bool(g2_scatter_lds_pairs))
    launch = G2_CACHE.get(key)
    if launch is None:
        launch = compile_gemm2_a4w4_port(BM=BM, BN=BN, BK=BK, use_nt=use_nt, HIDDEN_MAX=HIDDEN_MAX, epilog=epilog, INTER_MAX=INTER_MAX, a_dtype=a_dtype, b_dtype=b_dtype, topk=topk_key, SBM=SBM, persist=persist, cu_num=cu_key, g2_bhoist=g2_bhoist, g2_ascale_pf=g2_ascale_pf, g2_spart=g2_spart, g2_bf16_lds=g2_bf16_lds, out_dtype=out_dtype, enable_bias=enable_bias, g2_prefetch_ids=g2_prefetch_ids, use_valid_token_count=use_valid_token_count, g2_scatter_lds_pairs=g2_scatter_lds_pairs)
        G2_CACHE[key] = launch
    return launch

from flydsl.expr.typing import T
from flydsl.expr.typing import Int32 as _QInt32


# ---- launch plan and entry ----
MODEL_DIM = 4096
N_EXPERTS = 513
TOPK = 11
INTER_DIM = 512
BLOCK_M = 32
SORT_BLOCK = 256


# ---- activation quant folded into the sort's first launch ----
FQ_COLS = MODEL_DIM
FQ_WAVE = 64
FQ_VEC = 8
FQ_SEG = FQ_WAVE * FQ_VEC  # 512 columns per wave
FQ_WAVES = FQ_COLS // FQ_SEG  # 8 waves (512 threads) per token
FQ_SCALE_WORDS = FQ_COLS // 32 // 4  # i32 words of e8m0 scales per token
FQ_MAX_ROUTES = N_EXPERTS  # a token routes to an expert at most once
FQ_N32_SORT = (FQ_COLS // 32 + 7) // 8 * 8 * 32


def _fq_quant_token(token, tid, q_x, q_a1, ws_it, i32_scratch_base, words_lds=None):
    """One workgroup (8 waves) quantizes one bf16 row: fp4 row to q_a1, e8m0 scales (token order) to the
    workspace scratch at i32_scratch_base."""
    xv = _fq_load_row(token, tid, q_x)
    _fq_quant_row(xv, token, tid, q_a1, ws_it, i32_scratch_base, words_lds=words_lds)


def _view_bt(base_i64, elem_ir, shape, strides, nbytes):
    pt = fx.PointerType.get(elem_ir, address_space=fx.AddressSpace.Global, alignment=2)
    view = fx.make_view(fx.inttoptr(pt, base_i64), fx.make_layout(shape, strides))
    return fx.rocdl.make_buffer_tensor(view, num_records_bytes=fx.Int64(nbytes))


def _fq_load_row(token, tid, q_x):
    """This thread's 8 bf16 values of row ``token`` as f32."""
    wave = tid >> 6
    lane = tid & 63
    _copy_ld = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
    _tile_ld, _tv_ld = fx.make_layout_tv(
        fx.make_layout((1, FQ_WAVE), (FQ_WAVE, 1)),
        fx.make_layout((1, FQ_VEC), (FQ_VEC, 1)),
    )
    _thr_ld = fx.make_tiled_copy(_copy_ld, _tv_ld, _tile_ld).get_slice(lane)
    x_base = fx.Int64(fx.ptrtoint(fx.get_iter(q_x)))
    x_row = x_base + fx.Int64(token) * fx.Int64(FQ_COLS * 2) + fx.Int64(wave) * fx.Int64(FQ_SEG * 2)
    x_bt = _view_bt(x_row, fx.BFloat16.ir_type, (1, FQ_SEG), (FQ_SEG, 1), FQ_SEG * 2)
    sub = fx.slice(fx.zipped_divide(x_bt, _tile_ld), (None, (0, 0)))
    p_x = _thr_ld.partition_S(sub)
    x_frag = fx.make_fragment_like(p_x)
    fx.copy(_copy_ld, p_x, x_frag)
    return fx.Vector(fx.memref_load_vec(x_frag)).reshape((FQ_VEC,)).extf(T.vec(FQ_VEC, T.f32))


def _fq_quant_row(xv, token, tid, q_a1, ws_it, i32_scratch_base, words_lds=None):
    """Quantize the loaded row: fp4 to q_a1, its e8m0 scale words to LDS or the workspace."""
    wave = tid >> 6
    lane = tid & 63

    _copy_st = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int8)
    _tile_st, _tv_st = fx.make_layout_tv(
        fx.make_layout((1, FQ_WAVE), (FQ_WAVE, 1)),
        fx.make_layout((1, FQ_VEC // 2), (FQ_VEC // 2, 1)),
    )
    _thr_st = fx.make_tiled_copy(_copy_st, _tv_st, _tile_st).get_slice(lane)
    a1_base = fx.Int64(fx.ptrtoint(fx.get_iter(q_a1)))

    local_max = fx.Float32(0.0)
    for vi in range_constexpr(FQ_VEC):
        local_max = local_max.maximumf(fx.math.absf(xv[vi]))
    for sh_dist in (1, 2):
        peer = local_max.shuffle_xor(fx.Int32(sh_dist), fx.Int32(64))
        local_max = local_max.maximumf(peer)
    scale = fx.Int32(emit_mx_e8m0_scale(local_max.ir_value(), mode=MX_DEFAULT_ROUND_MODE, dtype=MxDtypeInt.FP4_E2M1))

    native_scale = (scale << 23).bitcast(fx.Float32)
    packed = fx.Int32(0)
    for k in range_constexpr(FQ_VEC // 2):
        packed = rocdl.cvt_scalef32_pk_fp4_f32(
            T.i32, fx.as_ir_value(packed), xv[2 * k].ir_value(), xv[2 * k + 1].ir_value(), native_scale.ir_value(), k
        )
    packed = fx.Int32(packed)
    packed_i8 = fx.Vector.from_elements([packed], dtype=fx.Int32).bitcast(fx.Int8)
    o_row = a1_base + fx.Int64(token) * fx.Int64(FQ_COLS // 2) + fx.Int64(wave) * fx.Int64(FQ_SEG // 2)
    o_bt = _view_bt(o_row, fx.Int8.ir_type, (1, FQ_SEG // 2), (FQ_SEG // 2, 1), FQ_SEG // 2)
    sub_o = fx.slice(fx.zipped_divide(o_bt, _tile_st), (None, (0, 0)))
    p_out = _thr_st.partition_D(sub_o)
    of = fx.make_fragment_like(p_out)
    fx.memref_store_vec(packed_i8, of)
    fx.copy(_copy_st, of, p_out)

    # lanes 0,16,32,48 pack the scales of lanes +0,+4,+8,+12 (4 consecutive 1x32 blocks) into one word
    s1 = scale.shuffle_xor(fx.Int32(4), fx.Int32(64))
    s2 = scale.shuffle_xor(fx.Int32(8), fx.Int32(64))
    s3 = scale.shuffle_xor(fx.Int32(12), fx.Int32(64))
    word = (scale & 0xFF) | ((s1 & 0xFF) << 8) | ((s2 & 0xFF) << 16) | ((s3 & 0xFF) << 24)
    is_writer = (lane & 15) == 0
    if words_lds is not None:
        # non-writer lanes store into the spare slot FQ_SCALE_WORDS
        lidx = wave * (FQ_SEG // 32 // 4) + (lane >> 4)
        _lds_store_raw(words_lds, word, is_writer.select(lidx, fx.Int32(FQ_SCALE_WORDS)))
        return
    widx = i32_scratch_base + token * FQ_SCALE_WORDS + wave * (FQ_SEG // 32 // 4) + (lane >> 4)
    fx.ptr_store(word, ws_it + fx.Int64(is_writer.select(widx, fx.Int32(0x7FFFFFFF))))


def _fq_copy_word(ws_it, q_scale_i8, i32_scratch_base, token, pos, w):
    """Copy scale word ``w`` (1x32 blocks 4w..4w+3) of ``token`` to sorted row ``pos`` in stage 1's tiled layout."""
    word = fx.ptr_load(ws_it + fx.Int64(i32_scratch_base + token * FQ_SCALE_WORDS + w))
    row_part = (pos >> 5) * FQ_N32_SORT + (pos & 15) * 4 + ((pos >> 4) & 1)
    base = row_part + (w >> 1) * 256 + (w & 1) * 2
    for b in range_constexpr(4):
        q_scale_i8[base + b * 64] = ((word >> (8 * b)) & 0xFF).to(fx.Int8)


PRO_BLOCK = 512


def _clamp_flat(flat, full, total):
    """``flat`` where the whole block stride is in range, else 0 past ``total``."""
    if full:
        return flat
    return (flat < fx.Int32(total)).select(flat, fx.Int32(0))

PRO_WAVES = PRO_BLOCK // 64
PRO_HIST = 2 * PRO_BLOCK  # histogram slots, >= N_EXPERTS, a whole number of block strides


@functools.cache
def _compile_prologue(n_tokens: int):
    """One launch: quantize token b in workgroup b, build the full expert histogram in every expert workgroup,
    scan it, scatter the workgroup's own expert's routes in token order, write each token's scales to its sorted
    rows, and zero ``out`` in the workgroups past the experts. No workgroup reads what another writes."""
    E = N_EXPERTS
    topk = TOPK
    unit = BLOCK_M
    BLK = PRO_BLOCK
    NW = PRO_WAVES
    cs_cols = max(E + 1, BLK + 1)
    n_pairs = topk * FQ_SCALE_WORDS
    assert E == BLK + 1

    @fx.struct
    class ProShared:
        cumsum: fx.Array[fx.Int32, cs_cols, 16]
        hist: fx.Array[fx.Int32, PRO_HIST, 16]
        slot: fx.Array[fx.Int32, BLK, 16]
        wts: fx.Array[fx.Float32, BLK, 16]
        scan: fx.Array[fx.Int32, NW, 16]
        words: fx.Array[fx.Int32, FQ_SCALE_WORDS + 1, 16]

    @flyc.kernel(known_block_size=[BLK, 1, 1])
    def moe_prologue_kernel(topk_ids: fx.Tensor, topk_weights_tensor: fx.Tensor, sorted_token_ids: fx.Tensor, sorted_weights_out: fx.Tensor, sorted_expert_ids: fx.Tensor, num_valid_ids: fx.Tensor, moe_buf: fx.Tensor, i32_tokens: fx.Int32, i32_moe_buf_elems: fx.Int32, q_x: fx.Tensor, q_a1: fx.Tensor, q_scale: fx.Tensor):
        bid = gpu.block_idx.x
        tid = gpu.thread_idx.x
        lane = tid % WARP_SIZE
        wave = tid // WARP_SIZE
        c_zero = fx.Int32(0)
        c_one = fx.Int32(1)
        c_E = fx.Int32(E)
        c_unit = fx.Int32(unit)
        c_topk = fx.Int32(topk)
        c_oob_idx = fx.Int32(2147483647)
        c_lo = fx.Int32(0xFFFF)
        lds = fx.SharedAllocator().allocate(ProShared).peek()
        cumsum_mr = lds.cumsum.ptr
        hist_mr = lds.hist.ptr
        slot_mr = lds.slot.ptr
        wts_mr = lds.wts.ptr
        scan_mr = lds.scan.ptr
        words_mr = lds.words.ptr
        if bid >= c_E:
            moe_buf_it = _buf_iter(moe_buf)
            zero_gid_v4 = (bid - c_E) * fx.Int32(BLK) + tid
            zero_stride_v4 = (gpu.grid_dim.x - c_E) * fx.Int32(BLK)
            _zero_moe_buf_grid_stride(moe_buf_it, zero_gid_v4, zero_stride_v4, i32_moe_buf_elems >> 2, c_oob_idx)
        if bid < c_E:
            my_expert = bid
            topk_it = _buf_iter(topk_ids)
            weights_it = _buf_iter(topk_weights_tensor)
            sorted_ids_it = _buf_iter(sorted_token_ids)
            sorted_w_it = _buf_iter(sorted_weights_out)
            total_assign = n_tokens * topk
            # token bid's routes from earlier tokens count toward its sorted rows; other workgroups need none
            lt_limit = (bid < i32_tokens).select(my_expert * c_topk, c_zero)
            n_hist_iters = (total_assign + BLK - 1) // BLK
            flats = []
            ids = []
            wvals = []
            for _si in range_constexpr(n_hist_iters):
                flat = fx.Int32(_si * BLK) + tid
                safe_flat = _clamp_flat(flat, (_si + 1) * BLK <= total_assign, total_assign)
                flats.append(flat)
                ids.append(_gld(topk_it, safe_flat))
                wvals.append(_gld(weights_it, safe_flat))
            # token bid's own expert ids, read up front for the scale scatter
            own_pair = (bid < i32_tokens) & (tid < fx.Int32(n_pairs))
            own_r = tid // fx.Int32(FQ_SCALE_WORDS)
            own_x = _gld(topk_it, own_pair.select(bid * c_topk + own_r, c_zero))
            # token bid's row, read up front (clamped: every expert workgroup loads a valid row)
            q_row = (bid < i32_tokens).select(bid, c_zero)
            xv = _fq_load_row(q_row, tid, q_x)
            for _hc in range_constexpr(0, PRO_HIST, BLK):
                _lds_store_raw(hist_mr, c_zero, fx.Int32(_hc) + tid)
            _lds_store_raw(slot_mr, c_zero, tid)
            if tid == c_zero:
                _lds_store_raw(cumsum_mr, c_zero, c_zero)
            gpu.barrier()
            for _si in range_constexpr(n_hist_iters):
                flat = flats[_si]
                expert_id = ids[_si]
                ok = (flat < fx.Int32(total_assign)) & (expert_id >= c_zero) & (expert_id < c_E)
                safe_e = ok.select(expert_id, fx.Int32(PRO_HIST - 1))
                # low half: the expert's route count; high half: its routes before token bid's (exact: T*topk < 2**16)
                if ok:
                    fx.atomic_add(hist_mr + fx.Int64(safe_e), (flat < lt_limit).select(fx.Int32(0x10001), c_one), syncscope="workgroup")
                if ok & (expert_id == my_expert):
                    token_id = flat // c_topk
                    topk_slot = flat - token_id * c_topk
                    _lds_store_raw(slot_mr, topk_slot + c_one, token_id)
                    _lds_store_raw(wts_mr, wvals[_si], token_id)
            # the quant's VALU work overlaps the histogram atomics in the LDS pipe
            if bid < i32_tokens:
                _fq_quant_row(xv, bid, tid, q_a1, None, None, words_lds=words_mr)
            gpu.barrier()
            # one prefix pass: padded counts of experts 0..BLK-1 (low 20 bits) and this expert's routes (bits 20+)
            raw_cnt = _lds_load_raw(hist_mr, tid) & c_lo
            padded = (raw_cnt + c_unit - c_one) // c_unit * c_unit
            s = _lds_load_raw(slot_mr, tid)
            h = s != c_zero
            cnt = h.select(c_one, c_zero)
            packed_val = padded | (cnt << fx.Int32(20))
            _pw, packed_incl = _allwave_inclusive_prefix_sum(packed_val, lane, wave, scan_mr, NW, WARP_SIZE)
            _lds_store_raw(cumsum_mr, packed_incl & fx.Int32(0xFFFFF), tid + c_one)
            gpu.barrier()
            # the one expert past BLK (E == BLK + 1, asserted above)
            tail_cnt = _lds_load_raw(hist_mr, fx.Int32(BLK)) & c_lo
            tail_pad = (tail_cnt + c_unit - c_one) // c_unit * c_unit
            total_padded = _lds_load_raw(cumsum_mr, fx.Int32(BLK)) + tail_pad
            my_start = _lds_load_raw(cumsum_mr, my_expert)
            is_last = my_expert + c_one >= c_E
            my_end = is_last.select(total_padded, _lds_load_raw(cumsum_mr, is_last.select(c_zero, my_expert + c_one)))
            if (bid == c_zero) & (tid == c_zero):
                nvalid_it = _buf_iter(num_valid_ids)
                _gst(nvalid_it, total_padded, c_zero)
                _gst(nvalid_it, i32_tokens, c_one)
            sorted_e_it = _buf_iter(sorted_expert_ids)
            blk_start = my_start // c_unit
            blk_end = my_end // c_unit
            _write_expert_id_blocks(sorted_e_it, my_expert, blk_start, blk_end - blk_start)
            # this expert's routes, ascending token order (tokens <= BLK: one token per thread)
            cnt_incl = packed_incl >> fx.Int32(20)
            pos = my_start + cnt_incl - cnt
            safe_pos = h.select(pos, c_oob_idx)
            sm1 = h.select(s - c_one, c_zero)
            pid = (sm1 << fx.Int32(24)) | tid
            w_val = _lds_load_raw(wts_mr, tid)
            _gst(sorted_ids_it, pid, safe_pos)
            _gst(sorted_w_it, w_val, safe_pos)
            n_routes = _lds_load_raw(hist_mr, my_expert) & c_lo
            fill_start = my_start + n_routes
            _fill_sentinel_slots(sorted_ids_it, sorted_w_it, fill_start, my_end - fill_start, fx.Int32(topk << 24) | i32_tokens, BLK, tid, c_oob_idx)
            # token bid's scales to the sorted row of each of its routes
            if (bid < i32_tokens) & (tid < fx.Int32(n_pairs)):
                r = tid // fx.Int32(FQ_SCALE_WORDS)
                w = tid - r * fx.Int32(FQ_SCALE_WORDS)
                x = own_x
                x_ok = (x >= c_zero) & (x < c_E)
                safe_x = x_ok.select(x, c_zero)
                rpos = _lds_load_raw(cumsum_mr, safe_x) + (_lds_load_raw(hist_mr, safe_x) >> fx.Int32(16))
                word = _lds_load_raw(words_mr, w)
                q_scale_i8 = _i8_global_ptr(q_scale)
                row_part = (rpos >> 5) * FQ_N32_SORT + (rpos & 15) * 4 + ((rpos >> 4) & 1)
                base = row_part + (w >> 1) * 256 + (w & 1) * 2
                if x_ok:
                    for b in range_constexpr(4):
                        q_scale_i8[base + b * 64] = ((word >> (8 * b)) & 0xFF).to(fx.Int8)

    @flyc.jit
    def launch_prologue(topk_ids: fx.Tensor, topk_weights_tensor: fx.Tensor, sorted_token_ids: fx.Tensor, sorted_weights_out: fx.Tensor, sorted_expert_ids: fx.Tensor, num_valid_ids: fx.Tensor, moe_buf: fx.Tensor, i32_tokens: fx.Int32, i32_moe_buf_elems: fx.Int32, q_x: fx.Tensor, q_a1: fx.Tensor, q_scale: fx.Tensor, n_grid: fx.Int32, stream: fx.Stream=None):
        stream = stream if stream is not None else fx.Stream(None)
        launcher = moe_prologue_kernel(topk_ids, topk_weights_tensor, sorted_token_ids, sorted_weights_out, sorted_expert_ids, num_valid_ids, moe_buf, i32_tokens, i32_moe_buf_elems, q_x, q_a1, q_scale)
        launcher.launch(grid=(n_grid, 1, 1), block=(BLK, 1, 1), stream=stream)

    return launch_prologue


# Compile-time choices: stage-1 LDS occupancy (waves_per_eu), intra-workgroup K split (k_wave) and K tile,
# stage-2 N tile and tile partition; per-token-count overrides go in _POINT_CFG.
_DEFAULT_CFG = dict(s1_wpe=2, s1_kw=4, s1_tk=512, g2_bn=128, g2_spart=402)
_POINT_CFG = {176: dict(g2_bn=256), 208: dict(g2_bn=256), 240: dict(g2_bn=256)}


@functools.cache
def _plan(n_tokens: int, device_index: int):
    """Compiled launchers and buffer sizes for one token count."""
    cfg = {**_DEFAULT_CFG, **_POINT_CFG.get(n_tokens, {})}
    max_padded = n_tokens * TOPK + N_EXPERTS * BLOCK_M - TOPK
    n_blocks = (max_padded + BLOCK_M - 1) // BLOCK_M
    sorted_rows = n_blocks * BLOCK_M
    mesh_stride = (n_tokens + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    ws_mesh_i32 = (N_EXPERTS * mesh_stride + 3) // 4
    ws_total = ws_mesh_i32 + N_EXPERTS + 1
    # the sort's first launch quantizes one token per expert workgroup
    assert n_tokens <= N_EXPERTS
    scratch_base = ws_total
    ws_total += n_tokens * FQ_SCALE_WORDS
    num_cu = torch.cuda.get_device_properties(device_index).multi_processor_count
    moe_buf_elems = n_tokens * MODEL_DIM // 2
    n_zero_blocks = min((moe_buf_elems + SORT_BLOCK - 1) // SORT_BLOCK, num_cu * 2)
    sort_grid = N_EXPERTS + n_zero_blocks

    # one token per thread in the route scatter, one token per expert workgroup in the quant
    assert n_tokens <= PRO_BLOCK and n_tokens * TOPK < 1 << 16
    assert N_EXPERTS * BLOCK_M + n_tokens * TOPK < 1 << 20
    launch_sort = _compile_prologue(n_tokens)
    stage1 = compile_mixed_moe_gemm1_common(
        model_dim=MODEL_DIM,
        inter_dim=INTER_DIM,
        experts=N_EXPERTS,
        topk=TOPK,
        tile_m=BLOCK_M,
        tile_n=64,
        tile_k=cfg["s1_tk"],
        doweight_stage1=False,
        a_dtype="fp4",
        b_dtype="fp4",
        out_dtype="fp4",
        act="silu",
        use_cshuffle_epilog=None,
        enable_bias=False,
        model_dim_pad=0,
        inter_dim_pad=0,
        persist_m=1,
        use_async_copy=True,
        waves_per_eu=cfg["s1_wpe"],
        k_batch=1,
        b_nt=2,
        gate_mode=GateMode.SEPARATED,
        a_scale_one=False,
        xcd_swizzle=0,
        k_wave=cfg["s1_kw"],
        v2_output_layout=True,
        n_rotate=True,
    )
    stage1_grid_y = min(min(n_tokens * TOPK * BLOCK_M, sorted_rows) // BLOCK_M, n_blocks)
    stage2 = get_g2(
        BLOCK_M,
        cfg["g2_bn"],
        256,
        True,
        8192,
        "atomic",
        INTER_DIM,
        "fp4",
        b_dtype="fp4",
        topk=TOPK,
        SBM=BLOCK_M,
        persist=False,
        cu_num=0,
        out_dtype="bf16",
        g2_bf16_lds=None,
        g2_spart=cfg["g2_spart"],
        enable_bias=False,
        g2_prefetch_ids=False,
        use_valid_token_count=False,
        g2_scatter_lds_pairs=False,
    )
    stage2_grid = min(n_blocks, _active_m_blocks_upper_bound(n_tokens, TOPK, N_EXPERTS, BLOCK_M, BLOCK_M))
    a2_scale_rows = (sorted_rows + 255) // 256 * 256
    return (
        launch_sort,
        stage1,
        stage2,
        dict(
            max_padded=max_padded,
            n_blocks=n_blocks,
            sorted_rows=sorted_rows,
            mesh_stride=mesh_stride,
            ws_mesh_i32=ws_mesh_i32,
            ws_total=ws_total,
            scratch_base=scratch_base,
            moe_buf_elems=moe_buf_elems,
            sort_grid=sort_grid,
            stage1_grid_y=stage1_grid_y,
            stage2_grid=stage2_grid,
            a2_scale_rows=a2_scale_rows,
        ),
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
    dev = hidden_states.device
    launch_sort, stage1, stage2, p = _plan(n_tokens, dev.index)
    i32, u8, f32 = torch.int32, torch.uint8, torch.float32
    stream = torch.cuda.current_stream(dev)

    a2 = torch.empty((p["sorted_rows"], INTER_DIM // 2), dtype=u8, device=dev)
    a2_scale = torch.empty(p["a2_scale_rows"] * (INTER_DIM // 32), dtype=u8, device=dev)
    sorted_ids = torch.empty(p["sorted_rows"], dtype=i32, device=dev)
    sorted_weights = torch.empty(p["sorted_rows"], dtype=f32, device=dev)
    sorted_expert_ids = torch.empty(p["n_blocks"], dtype=i32, device=dev)
    num_valid_ids = torch.empty(2, dtype=i32, device=dev)
    a1 = torch.empty((n_tokens, MODEL_DIM // 2), dtype=u8, device=dev)
    a1_scale = torch.empty((p["sorted_rows"], MODEL_DIM // 32), dtype=u8, device=dev)
    _run_compiled(
        launch_sort,
        topk_ids,
        topk_weights,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        out.view(i32),
        n_tokens,
        p["moe_buf_elems"],
        hidden_states,
        a1.view(-1),
        a1_scale.view(-1),
        p["sort_grid"],
        fx.Stream(stream),
    )

    empty_f32 = torch.empty(0, dtype=f32, device=dev)
    _run_compiled(
        stage1,
        ptr_arg(a2.view(-1)),
        ptr_arg(a1.view(-1)),
        ptr_arg(w1.view(-1)),
        ptr_arg(a1_scale.view(-1)),
        ptr_arg(w1_scale.view(-1)),
        ptr_arg(sorted_ids),
        ptr_arg(sorted_expert_ids),
        ptr_arg(empty_f32),
        ptr_arg(num_valid_ids),
        ptr_arg(empty_f32),
        ptr_arg(a2_scale),
        n_tokens,
        2 * INTER_DIM,
        MODEL_DIM,
        p["stage1_grid_y"],
        1.0,
        1.0,
        1.0,
        1.0,
        float("inf"),
        stream,
    )

    _run_compiled(
        stage2,
        a2.data_ptr(),
        a2_scale.data_ptr(),
        w2.data_ptr(),
        w2_scale.data_ptr(),
        sorted_expert_ids.data_ptr(),
        num_valid_ids.data_ptr(),
        sorted_ids.data_ptr(),
        sorted_weights.data_ptr(),
        out.data_ptr(),
        n_tokens,
        p["n_blocks"],
        p["stage2_grid"],
        INTER_DIM,
        MODEL_DIM,
        out.data_ptr(),
        out.data_ptr(),
        stream,
    )
