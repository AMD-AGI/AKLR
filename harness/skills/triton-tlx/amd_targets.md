# AMD targets

## Resource limits

| gfx950 fact | Decision |
|---|---|
| A wave has 64 lanes. [Matrix core guide](../kernel-optimization-book/hardware/gfx950/matrix_core.md) § Lane layout | Rebuild the thread map before a layout port. An evenly distributed FP32 accumulator needs about `BM * BN / (64 * num_warps)` registers per lane. |
| A CU has 160 KiB of LDS. Allocation uses 1280-byte units. [Triton debugging](../kernel-optimization-book/triton/debugging.md) §2 | Round `metadata.shared` up to the allocation unit. Divide 163840 by that size for the LDS limit on resident workgroups. Take the integer part. |
| A SIMD has a register budget of 512 in wave units. [Grid pricing](../kernel-optimization-book/gemm/grid_pricing.md) §1 | Check the allocated count in units of eight. A count above 256 leaves only one wave per SIMD. Include AGPRs once. |
| A direct copy can move 16 bytes per lane. [Data path](../kernel-optimization-book/gemm/datapath.md) §5 | Check contiguous addresses and the instruction width before you add a slot. |

For inter-wave overlap, the gfx950 tutorial uses eight waves.
Test that launch first. See `fbtriton@7d363b280cfd:third_party/tlx/tutorials/amd_gemm_warp_pipeline.py:166`.

## Scaled MFMA and FP4 upcast

Separate the data format from the scale convention.

- **FP8 with row and column scales.** For OCP E4M3, pair `torch.float8_e4m3fn` with `tl.float8e4nv`.
  [The FP8 probe](examples/04-fp8-mma.py) stores bytes in `tl.uint8` slots and bitcasts after the load.
  Apply scales to the FP32 accumulator when the contract permits it. Check the required rounding point.
- **MX operands.** Keep packed E2M1 data and E8M0 scales in separate byte tiles.
  Use `tl.dot_scaled`. uTLX has no `tlx.dot_scaled`.
  Check for `v_mfma_scale_f32` on compatible pairs.
  The 16×16×128 and 32×32×64 instructions use scale blocks of 32 K elements for FP8, FP6 and FP4.
  A lane selects one of four scale bytes. Group adjacent scales by the consuming lane.
  Use E8M0 byte 127 for unity. Byte 255 represents NaN.
  See [Scaled MFMA](../kernel-optimization-book/hardware/gfx950/matrix_core.md) §7.2 and
  [scale loads](../kernel-optimization-book/triton/gluon/mfma.md) §2.
- **BF16 activations and FP4 weights.** Compare the BF16 and E2M1 form of `tl.dot_scaled` with direct packed loads.
  Check for `v_cvt_scalef32_pk_bf16_fp4` and BF16 MFMA in the upcast path.
  Check nibble order, scale placement and lane order before you compare times.
  See [the A16W4 references](porting.md#reference-files), especially `moe_mxfp/gfx950_a16w4_decode.py`.
  uTLX does not export `amd_scaled_upcast_fp4`.

## gfx1250

The wave32 WMMA design in `fbtriton@7d363b280cfd:third_party/tlx/ops/kernels/flash_attn/gfx1250_bwd.py:3`
needs a different lane map. Its target's [WMMA and descriptor APIs](porting.md#missing-exports) are absent here.
