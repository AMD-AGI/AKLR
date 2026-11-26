"""The few helpers of aiter's FlyDSL kernels (``aiter/ops/flydsl/kernels``: ``kernels_common``,
``mfma_preshuffle_pipeline``, ``tensor_shim``) these kernels use, copied so that they build whatever aiter
the image ships: aiter 0.1.23 has no ``set_slp_vectorize_once_used`` and another ``_run_compiled``."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir

_SLP_VECTORIZE_ONCE_USED = "slp-vectorize-once-used"


def ceildiv(numer, denom):
    """Ceiling division preserving Python-int or DSL-scalar operand types."""
    return (numer + denom - 1) // denom


def split_row_major_2d(index, minor_extent):
    """Split a linear row-major index into (major, minor)."""
    return index // minor_extent, index % minor_extent


def xcd_remap_bx_by(bx, by, c_m, *, tile_m: int, tile_n: int, N: int, xcd_swizzle: int, num_xcds: int = 8):
    """Remap (bx, by) for L2-cache reuse via XCD swizzle: linearize the grid round-robin across ``num_xcds``
    XCDs so that contiguous workgroup ids stay on one XCD, then re-tile that order M-major in groups of
    ``xcd_swizzle`` M tiles, the last group holding what is left. No-op when ``xcd_swizzle <= 0``.

    ``c_m`` is the dynamic ``fx.Index`` of M; the rest are compile-time ints."""
    if xcd_swizzle <= 0:
        return bx, by
    c1 = fx.Index(1)
    c_tm = fx.Index(tile_m)
    gx = fx.Index((N + tile_n - 1) // tile_n)
    gy = (c_m + c_tm - c1) // c_tm
    linear_id = bx * gx + by
    num_wgs = gx * gy
    c_xcds = fx.Index(num_xcds)
    q = num_wgs // c_xcds
    r = num_wgs % c_xcds
    xcd = linear_id % c_xcds
    in_xcd = linear_id // c_xcds
    clip = (xcd < r).select(xcd, r)
    wgid = xcd * q + clip + in_xcd
    group = fx.Index(xcd_swizzle)
    num_wgid_in_group = group * gx
    first_pid_m = wgid // num_wgid_in_group * group
    remaining_m = gy - first_pid_m
    group_size_m = (remaining_m < group).select(remaining_m, group)
    wgid_in_group = wgid % num_wgid_in_group
    return first_pid_m + wgid_in_group % group_size_m, wgid_in_group // group_size_m


@functools.cache
def _slp_once_used_available():
    """Whether this FlyDSL's LLVM has the slp-vectorize-once-used option and a way to probe for it."""
    try:
        from flydsl._mlir._mlir_libs import _mlirDialectsFly as fly

        previous = fly.set_llvm_option_bool(_SLP_VECTORIZE_ONCE_USED, False)
        fly.set_llvm_option_bool(_SLP_VECTORIZE_ONCE_USED, previous)
    except (ImportError, AttributeError, RuntimeError):
        return False
    return True


def set_slp_vectorize_once_used(jit_fn, enabled):
    """Set LLVM's slp-vectorize-once-used on this JIT to ``enabled``. FlyDSL 0.4.1 has the option on by
    default; older FlyDSL has no such option (passing it fails compilation) or no way to probe for it, so the
    hint is attached only when the option exists."""
    if _slp_once_used_available():
        options = jit_fn.compile_hints.setdefault("llvm_options", {})
        options[_SLP_VECTORIZE_ONCE_USED] = bool(enabled)
    return jit_fn


def run_compiled(exe, *args):
    """The first call compiles **and** runs the kernel (``flyc.compile(exe, *args)``); later calls dispatch
    through the cached compiled function."""
    cf = getattr(exe, "_cf", None)
    if cf is not None:
        cf(*args)
        return
    try:
        exe._cf = flyc.compile(exe, *args)
    except Exception:
        # flyc.compile leaks its ir.Context on failure: pop it so that a retry starts clean
        try:
            while ir.Context.current is not None:
                ir.Context.current.__exit__(None, None, None)
        except Exception:  # noqa: BLE001, S110
            pass
        raise
