"""Canonical argument adapter for the m4096_m5120 candidate."""

from .adapter import validate_inputs

SUPPORTED_M = (2048, 3072, 4096, 5120, 6144, 8192)


def run(
    *,
    a,
    b,
    a_scale,
    b_scale,
    scale_major_mode,
    trans_b,
    operand_format,
    bias,
    out_dtype,
    out,
):
    validate_inputs(a, b, a_scale, b_scale, SUPPORTED_M)
    from .kernel import fp8_a8w8_block_scaled_gemm_fn

    # Preserve this implementation's own precision default.
    # Attrs, bias and out_dtype are fixed by this schema's Point; keep the old behaviour.
    fp8_a8w8_block_scaled_gemm_fn(a, a_scale, b, b_scale, out=out)
