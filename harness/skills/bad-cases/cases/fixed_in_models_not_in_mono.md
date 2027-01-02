# Do not fix a model in one of its two places only

## Rule

A model can have code in both `aklr/plugins/sglang/models/` and `aklr/plugins/sglang/monokernels/`, and both run in one
server: with `--enable-amd-monokernel` the prefill still goes through `models/`. A bug fixed in one, or a change to how
it keeps SGLang's data (a cache, a buffer, a slot), has to be made in the other too.

## Bad case

SGLang 1.0.0 keeps Qwen3.8's waiting index keys in 4 places a request, too few for a verify step, which makes the index
of generated tokens wrong. `models/qwen38_flash_next/qsa/layer.py` was fixed to use 8.
`monokernels/qwen38_flash_next/spec.py` kept 4.

## Why it is wrong

With mono on, about 9 in 10 index blocks of generated tokens were wrong in a simulation, with no error. The evaluation
of each side passed: the places are an input there.

## Do instead

Keep a copy on each side, both the same, and name the other in the docstring of each.

## Check

- Does the model have a directory in the other module, with the code this change fixes?
- Does the change move or resize SGLang's data that the other side reads or writes?
