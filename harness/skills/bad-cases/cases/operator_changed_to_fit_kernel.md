# Do not change an operator to fit a kernel

## Rule

An operator describes the call, not a kernel: `definition` says what the caller passes in and what it gets back, and
`supports` refuses only what the engine's own function cannot take or what no kernel of the operator is meant to
handle, such as a tensor that is not contiguous. If one kernel cannot handle some inputs, fix that kernel. Do not
exclude those inputs in `definition` or in `supports`.

## Bad case

On the old main, the DeepSeek-V4 FlyDSL kernel for `fp8_paged_mqa_logits@1.0` used 32-bit offsets, so it could not
read a KV cache larger than 2 GiB. Instead of fixing the kernel, the agent added a size limit (`_BYTE_LIMIT`) to the
operator's definition. The user caught it before PR #96 was opened.

## Why it is wrong

All kernels of the operator share its `definition` and `supports`. The limit came from one kernel, not from
the operator, so it took those inputs away from every kernel and hid the kernel's bug.

## Do instead

Fix the kernel so it handles every input it can be given. Here the kernel switched to 64-bit addressing for caches
of 2 GiB or more, and test cases larger than 2 GiB were added. Some inputs can fall back to the original
implementation instead ([slow_fallback_inside_kernel.md](slow_fallback_inside_kernel.md)). If neither works, tell
the user and ask; do not change the operator.

## Check

- Would this limit still be needed if this kernel did not exist? If not, it belongs to the kernel.
- Does a condition or comment in `definition` or `supports` come from how one kernel works (32-bit offsets, LDS size)?
