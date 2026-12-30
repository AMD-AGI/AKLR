# Do not hide a slow fallback inside a kernel

## Rule

If a kernel is slow on some inputs or cannot handle them, fix the kernel, or let those inputs fall back to the
original implementation. Do not add a slow path inside the kernel for them.

## Bad case

On the old main, the DeepSeek-V4 FlyDSL kernel for `fp8_paged_mqa_logits@1.0` could not read a KV cache larger
than 2 GiB. After the size limit in the operator's definition was rejected
(see [operator_changed_to_fit_kernel.md](operator_changed_to_fit_kernel.md)),
the agent made the kernel compute those inputs in plain PyTorch instead. The results were correct, but 20-60x
slower than aiter. No test case was larger than 2 GiB, so the evaluation did not see it. The user caught it.

## Why it is wrong

AKLR uses a kernel on a workload by how it did on that workload's test inputs. Here every test input was under
2 GiB, where the kernel was faster than aiter, so AKLR used it for larger caches too, where it was much slower.

## Do instead

- If the kernel file's `workloads` give the size as a fixed value, fix the kernel, or leave that size out of
  them so it falls back to the original implementation.
- If they give it as a range or leave it unwritten, the kernel is used at every size the range covers, so fix the
  kernel, or narrow the range.

Here the kernel took any size, so it was fixed: 64-bit addressing for caches of 2 GiB or more, the PyTorch
path removed, and test cases larger than 2 GiB added.

## Check

- Does the kernel take a different path for some inputs (PyTorch code, a simpler loop, a call to another
  library)?
- Do test cases cover that path, and was it timed against the baseline?
