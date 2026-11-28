---
title: "The baseline you time against can return wrong values, and a benchmark that checks only the candidate does not see it"
kind: pitfall
scope: [aiter gemm_a4w4 asm path at K % 256 != 0, hipBLASLt MX GEMMs through torch._scaled_mm, any baseline a kernel is timed against]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 (SNR against the fp64 product of the dequantized operands, every check an evidence line names run again on a second GPU); the first Scope bullet and the Unverified record rest on field records, each with its N under Evidence"
sources:
  - cases/biased_topk_eager_host_time.md
---

# A wrong baseline

## Symptom

A kernel's speedup can rest on a baseline that returns wrong values without raising. On MI355X, with the
libraries called directly (torch 2.11.0+rocm10.0.0, aiter `a6c759b1f`), aiter's asm `gemm_a4w4` does it at
K % 256 != 0 when the E8M0 scale padding is `0x7F` *(field, E7)*; the hipBLASLt MX GEMMs return correct values
there but round their bf16 output toward zero, which matters when one of them is the reference. No time was
measured against a wrong baseline: check every baseline's output against the fp64 or fp32 product of the
dequantized operands at every size you time.

- **aiter `gemm_a4w4`, asm path (`bpreshuffle=True`), MXFP4, K not a multiple of 256**: the kernel reads the E8M0
  scale columns that pad K/32 up to a multiple of 8 (K rounded up to 256) as real scales. With them at 1.0 (`0x7F`)
  the output reads −10.25 to +4.46 dB against the fp64 product of the dequantized operands and nothing raises, at
  every shape tested: K % 256 = 64, 128 and 192, K 320–7232, M 32–4096, N 1024–7168 (−0.67 / 1.17 / 4.34 dB at
  1024×1024×2880 / 2944 / 3008, −4.89 dB at 1024×1024×1088, −0.52 dB at 32×7168×2880) *(field, E7, E11)*. The
  figure moves with the shape and the data, so no fixed dB value identifies the fault; any value far under 55 dB
  does. With those columns at `0x00` the same call reads 55.11–55.61 dB, as at K % 256 == 0 (55.54–55.60 dB)
  *(field, E7, E10, E11)*. aiter's `dynamic_mxfp4_quant(shuffle=True)` scales read the same as `0x00` padding;
  aiter's `shuffle_scale()` applied to scales quantized with `shuffle=False` pads with `0x7F` and gives the wrong
  result *(field, E7)*. aiter's CK path `gemm_a4w4_blockscale` raises `This GEMM is not supported!` at every
  K % 256 != 0 tested and runs at K % 256 == 0 *(field, E7)*.
- **hipBLASLt MXFP8 and MXFP4 through `torch._scaled_mm`, K % 256 == 128**: correct on torch 2.11.0+rocm10.0.0
  (HIP 7.15): with bf16 output 49.59–49.63 dB and 8 of 8 calls bit-identical at 4096×4096×2944, 8192×5120×2944,
  8192×5120×4224, 4096×4096×3200, 1024×1024×1152 and 256×1024×384 (MXFP8) and 4096×4096×2944 (MXFP4), as at
  4096×4096×3072 (49.60 dB) *(field, E8)*. torch raises at K % 256 = 64 and 192 (512×512×2880 and 512×512×3008):
  it takes MX block scaling only at K a multiple of 128, so those K never reach hipBLASLt *(field, E8)*. Another
  ROCm version returned values that varied from call to call (§ Unverified records): on a version not listed
  here, call twice and compare the outputs bitwise, and against the fp64 reference, before timing against it.
- **hipBLASLt MX GEMMs with bf16 output round toward zero**: 49.56–49.63 dB at every well-scaled shape tested
  (MXFP4 and MXFP8, M 128–16384, K 384–8192, K % 256 = 0 and 128), where aiter `gemm_a4w4` reads 55.60 dB on MXFP4
  8192×8192×8192 *(field, E8, E9, E10)* and the nearest-even bf16 rounding of the exact product 55.58–55.62 dB
  *(field, E10)*. |out| ≤ |ref| on 99.46–100% of the elements *(field, E9)*, and the SNR equals that of the exact
  product truncated to bf16 within 0.03 dB *(field, E10)*. An fp32 output is rejected *(field, E9)*.

## Root cause

- The library accepts a shape its kernel does not support and computes on it (the a4w4 asm path, hipBLASLt's
  MXFP8 kernel), or rounds the output toward zero instead of to nearest even, which caps the SNR of a correct
  MX result against an fp32 reference.
- A benchmark that calls the baseline only to time it compares the baseline's output with nothing: a baseline
  that raises is reported, one that returns wrong values is not. The candidate is checked against
  the reference, so a wrong baseline does not fail a correct
  candidate: it becomes the denominator of the size's speedup.

## How to detect

- Run the baseline through the gate you run your kernel through, at every size you time, against an fp32
  reference built from the dequantized operands (`../gemm/correctness.md` §1, the fifth of the gate
  shapes).
- Check which kernel the baseline launched, and that it is the path you meant to beat
  (`../gemm/measurement.md` §7).
- Flag MXFP4 and MXFP8 sizes whose K is not a multiple of 256. A benchmark that admits any K
  that is a multiple of 64 and times against aiter's `gemm_a4w4` includes them.
- Do not take a hipBLASLt MX output with bf16 output as the reference for an MX kernel: it rounds toward zero, so
  it reads 49.19–49.61 dB from the fp64 product of the dequantized operands where a correctly rounded bf16 output
  reads 55.58–55.89 dB (MXFP4 and MXFP8, M 128–16384, K 512–8192, K % 256 = 0 and 128), and a correctly rounded
  result judged against it reads only 47.76–47.83 dB, 47.25 dB on heavy-tailed data *(field, E10)*. With fp16
  output hipBLASLt rounds to nearest: 73.65 dB against a 73.66–73.67 dB ceiling at MXFP8 16384×4096×4096 and
  512×512×512 *(field, E10)*. Set the SNR bar from what nearest-even rounding of the fp64 reference itself reads on
  your data, not from a constant: 55.58–55.62 dB on well-scaled operands, 55.89 dB on heavy-tailed ones (MXFP8
  2048×2048×2048, scales 2^-20 to 2^20) *(field, E10)*.

## Fix or workaround

- Pad K to a multiple of 256 for these vendor calls (zero data, E8M0 scale 127) and price the
  padded work at the real M·N·K, or drop the vendor column at those shapes (S4).
- Build references from the dequantized operands in fp32, not from a vendor output.
- A size's speedup over a baseline that fails your check is not a measured gain. Report the baseline's
  failure with the size.

## Scope

- Measured in 2026-10 on MI355X, torch 2.11.0+rocm7.2 (HIP 7.2.26015), aiter `c16d44b93` from the image, called
  directly; the a4w4 and MXFP8 items again in 2026-11 on torch 2.11.0+rocm10.0.0 (HIP 7.15), the a4w4 one on aiter
  `dbd8bf5`, with scales padded `0x7F` (E5, E6).
- The scale padding decides the a4w4 item. On aiter `gemm_a4w4` (asm path, `bpreshuffle=True`, MXFP4) at
  K % 256 != 0, padding columns at `0x00` (what `dynamic_mxfp4_quant(shuffle=True)` writes) give 55.43–55.59 dB
  and padding at `0x7F` −4.89 to +4.32 dB with no error, at M 32–1024, N 1024–7168, K 1088–4160 *(field, E11)*. If
  you build scales yourself (your own quantizer, a reference, a K-padding step that fills padding scale columns
  with 127), zero the padding columns, or check the baseline's SNR at a K % 256 != 0 size before timing against
  it. At K % 256 == 0 there are no padding columns and the fill does not matter: `0x00`, `0x7F` and aiter's own
  scales read 55.54–55.57 dB, on the untuned heuristic choice and on the tuned 32×128 asm kernel alike
  *(field, E11)*. The hipBLASLt items matter when you build your own vendor column or reference.

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- Symptom, on torch 2.11.0+rocm7.2: hipBLASLt MXFP8 through `torch._scaled_mm` at K % 256 == 128 read SNR
  26–49 dB, different from call to call, at 8192×5120×2944, 4096×4096×2944 and 8192×5120×4224; torch accepted the
  shapes. The MXFP4 path did not show it *(field, E2)*.

## Evidence

E2's SNR values were written down once; the raw output was not kept.

- E2 [2026-10, gfx950, torch 2.11.0+rocm7.2 hipBLASLt, N=?, adapter validation, repeated calls] torch._scaled_mm MXFP8 26–49 dB varying from call to call at 8192×5120×2944, 4096×4096×2944, 8192×5120×4224; MXFP4 unaffected (MX dense GEMM)
- E5 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0 aiter dbd8bf5, N=3 calls per cell, SNR against the fp64 product of the dequantized operands] `gemm_a4w4` called with `bpreshuffle=True`, M×N 1024×1024 and 256×3072: with the scale padding at `0x7F`, 5.93–10.88 dB at K = 2880, 2944 and 3008 and 7.41–7.54 dB at K = 4160, none raising; with it at `0x00` or with aiter's own `dynamic_mxfp4_quant(shuffle=True)` scales, 55.59–55.62 dB; the CK path `gemm_a4w4_blockscale` raised `This GEMM is not supported!` at those K (MXFP4 dense GEMM)
- E6 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0 (HIP 7.15) hipBLASLt, N=8 calls per shape, SNR against the fp64 product of the dequantized operands, each call compared bitwise with the first] `torch._scaled_mm` MXFP8 with bf16 output: 49.60 dB at 4096×4096×2944, 8192×5120×4224 and three more shapes with K % 256 == 128, every call bit-identical and none raising, as at K % 256 == 0 (49.59–49.61 dB) (MX dense GEMM)
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, torch 2.11.0+rocm10.0.0, aiter a6c759b1f, N=3, SNR against the fp64 product of the dequantized operands, 3 calls per process, run again on a second GPU] aiter `gemm_a4w4` asm (`bpreshuffle=True`, no tuned config) at K % 256 = 64, 128, 192: scale padding `0x7F` −10.25 to +4.46 dB, none raising (−0.67 / 1.17 / 4.34 dB at 1024×1024×2880 / 2944 / 3008, −0.64 / 1.26 / 4.46 dB at 256×3072×2880 / 2944 / 3008, −10.25 dB at 1024×1024×320, 2.78 dB at 4096×4096×7232); `shuffle_scale()` of `shuffle=False` scales the same values; padding `0x00` and `dynamic_mxfp4_quant(shuffle=True)` 55.11–55.59 dB; at K % 256 == 0 every fill 55.55–55.60 dB; CK `gemm_a4w4_blockscale` raised at every K % 256 != 0 and ran at K % 256 == 0 (MXFP4 dense GEMM, M 32–8192, N 1024–8192, K 320–8192) check: checks/pitfalls__baseline_silently_wrong__00_symptom/check_1.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, torch 2.11.0+rocm10.0.0, aiter a6c759b1f, N=3, SNR against the fp64 product of the dequantized operands, 8 calls per process compared bitwise with the first, run again on a second GPU] `torch._scaled_mm` (hipBLASLt) bf16 output, random E8M0 scales: MXFP8 49.60 dB at 4096×4096×2944, 8192×5120×2944, 8192×5120×4224 and 4096×4096×3200, 49.59 dB at 1024×1024×1152, 49.63 dB at 256×1024×384, MXFP4 49.61 dB at 4096×4096×2944 (K % 256 == 128), MXFP8 49.60 dB at 4096×4096×3072; 8 of 8 calls bit-identical at each; MXFP8 512×512×2880 and 512×512×3008 rejected by torch; aiter `gemm_a4w4` 55.60 dB at MXFP4 8192×8192×8192 (MX dense GEMM) check: checks/pitfalls__baseline_silently_wrong__00_symptom/check_1.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, torch 2.11.0+rocm10.0.0, aiter a6c759b1f, N=3, SNR against the fp64 product of the dequantized operands, 2 calls per process, element-wise comparison of |out| with |ref|, run again on a second GPU] `torch._scaled_mm` (hipBLASLt) bf16 output: MXFP4 8192×8192×8192 49.61 dB, |out| ≤ |ref| on 99.996% of the elements; MXFP8 16384×4096×4096 49.60 dB, 99.46%; MXFP4 1024×1024×1024 49.60 dB, 100%; MXFP8 1024×1024×1024 49.60 dB, 99.52%; MXFP8 128×7168×512 49.61 dB, 99.55%; fp32 output rejected at 256×256×512 (MX dense GEMM) check: checks/pitfalls__baseline_silently_wrong__00_symptom/check_1.py
- E10 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, torch 2.11.0+rocm10.0.0, aiter a6c759b1f, N=3, SNR against the fp64 product of the dequantized operands, 3 calls per process, run again on a second GPU] random e2m1 / e4m3 codes with E8M0 scales 2^-3 to 2^2 (one place normal ×4 data with scales 2^-20 to 2^20), each output against the exact reference and against arms that round the reference: hipBLASLt bf16 49.56–49.61 dB at MXFP4 8192×8192×8192, 4096×4096×2944, 128×7168×2048 and MXFP8 16384×4096×4096, 4096×4096×2944, 128×4096×7168, 512×512×512, 49.19 dB on the heavy-tailed 2048×2048×2048, each within 0.03 dB of the reference truncated to bf16; reference rounded to nearest-even bf16 55.58–55.62 dB, 55.89 dB heavy-tailed; that rounded reference judged against the hipBLASLt output 47.76–47.83 dB, 47.25 dB heavy-tailed; hipBLASLt fp16 output 73.65 dB against 73.66 / 73.67 dB nearest-even at MXFP8 16384×4096×4096 / 512×512×512; aiter `gemm_a4w4` with `0x00` padding 55.61 / 55.61 / 55.62 / 55.59 dB at 8192×8192×8192, 4096×4096×2944, 128×7168×2048, 32×4096×7168; control: hipBLASLt MXFP8 4096×4096×4096 timed against itself, no difference (MX dense GEMM) check: checks/pitfalls__baseline_silently_wrong__02_how_to_detect/check_1.py
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, torch 2.11.0+rocm10.0.0, aiter a6c759b1f, N=3, SNR against the fp64 product of the dequantized operands, 3 calls per process, run again on a second GPU] aiter `gemm_a4w4` asm at K % 256 != 0: padding `0x00` and `dynamic_mxfp4_quant(shuffle=True)` 55.43–55.59 dB, padding `0x7F` −0.64 / 1.22 / 4.32 / 0.95 dB at 1024×1024×2880 / 2944 / 3008 / 4160, −4.89 dB at 1024×1024×1088, −0.65 / 0.96 dB at 256×3072×2880 / 4160, −0.52 dB at 32×7168×2880, none raising; at K % 256 == 0 (1024×1024×3072 and ×4096, 256×3072×3072, 32×7168×3584) every fill 55.54–55.57 dB, on the untuned choice and on the tuned 32×128 asm kernel (MXFP4 dense GEMM) check: checks/pitfalls__baseline_silently_wrong__04_scope/check_1.py
- S4 the adapter's K padding (data 0, scale 127) and its extra-work percentage
