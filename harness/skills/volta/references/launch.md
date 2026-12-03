# The Launch File on AMD

Sources, at `886c9fd`: `amd.rs` is `crates/volta_pipeline/src/frontend/amd.rs`, `launch_file.rs` and
`config.rs` are in `crates/frontend/volta_ptx_analysis/src/`, and `A/` is
`crates/frontend/volta_amd_analysis/src/`. The refusals of element width, `kind`, unknown keys, empty
arrays, `contents`, bases, block, grid, `sym`, a wide `int` and `globals` were also reproduced with both
builds, as were a pointer written as two `int` words and an overrun into an adjacent array passing.

## Fields

Unknown keys are errors (`launch_file.rs:189-209`).

| Field | What Volta does with it on AMD |
|---|---|
| `kernel` | The kernel to run; without it, the ISA's only `.amdhsa_kernel` (`amd.rs:29-32`). |
| `block` | Required. One to three numbers, missing ones 1 (`launch_file.rs:211-235`). The workgroup: 1 to 63 work-items (one wave, the other lanes inactive) or a multiple of 64 up to 1024 (`A/eval/launch.rs:126-134`). |
| `grid` | One to three numbers, nonzero. Only workgroup (0, 0, 0) runs (`amd.rs:127`), so the grid reaches the kernel through the hidden arguments you write, nothing else. |
| `dynamic_shared_bytes` | Added to the descriptor's `.amdhsa_group_segment_fixed_size`; the sum is the LDS size, at most 160 KiB (`A/eval/interp.rs:102-113`). |
| `arrays[].name` | Unique (`config.rs:233-240`). |
| `arrays[].kind` | `in` or `out` only; `inout` and `index` are refused (`amd.rs:146-158`). |
| `arrays[].dtype` or `elem_width` | Only its byte width is read: 4 is a word array, 2 is a bf16 array, anything else is refused (`amd.rs:162-170`). `f16`, `i16` and `u16` are therefore read as bf16. |
| `arrays[].shape` or `len` | The element count, nonzero (`config.rs:202-207`). |
| `arrays[].base` | A number or `"0x..."`, a multiple of the element width and of 4 (`config.rs:222-231`, `A/eval/global.rs:391-395`), overlapping no array and not the argument buffer (`config.rs:242-249`, `A/eval/global.rs:415-425`). Without it, the next 64 KiB boundary from `0x10000`, which is the previous array's end when its size is a multiple of 64 KiB (`launch_file.rs:163-187`). |
| `arrays[].contents` | Concrete 32-bit words, `in` arrays only (`launch_file.rs:135-161`), word arrays only, exactly one per element (`A/eval/global.rs:136-143`). |
| `params[]` | The kernel-argument buffer at `0x1000` (`amd.rs:17`), each entry at the next offset aligned to its own size (`amd.rs:117-122`): `int` is 4 bytes and must fit an i32, `ptr` is the 8 bytes of an array's base, `float` is an exact f32; `sym` and `struct` are refused (`amd.rs:183-214`). |
| `globals`, `max_instructions` | `globals` is refused (`amd.rs:101-105`); `max_instructions` is not read on AMD at either commit, so only `_volta.py`'s CPU limit ends a long run. |
| `spec`, `dims` | Output equivalence; verify does not use them. |
| `cta`, `cluster` | Master only; `cta` does not change the AMD workgroup (`amd.rs:142@master`). |

## What an array is to Volta

- **Memory.** The arrays and the argument buffer are all the global memory there is. A word load
  must lie whole inside one array, at a multiple of its element size from the base
  (`A/eval/global.rs:76-84`); a 16-bit load reads the word that holds it (`A/eval/buffer.rs:236-256`).
- **`in`.** Each element is a symbol, a real number, not a bit pattern: float arithmetic and moves accept
  it, integer and bitwise instructions abort on it. With `contents` each word is concrete, so it can be
  an address, a count or a branch condition (`A/eval/global.rs:167-190`). A store to it aborts
  (`A/eval/global.rs:245-254`).
- **`out`.** Every stored word is read as an f32, since a launch carries no output type (`amd.rs:151-152`):
  a concrete word that decodes to a NaN aborts. It can be loaded only where this workgroup already
  stored it (`A/eval/global.rs:200-213`). An array the kernel reads before writing and also writes has
  no `kind`.
- **Not recorded.** The event graph holds LDS accesses, waits and barriers only; global accesses are
  never checked for races (`A/analysis.rs:57-59`).

## What the ISA text must carry

One quoted `.amdgcn_target` naming gfx950 (`A/frontend/parse.rs:275-287`, `A/lower/mod.rs:80-85`), the
kernel's label, a body ending at `.section` or `.Lfunc_end*` with only `.L` or numeric labels and the
`.p2align`, `.file`, `.loc` and `.cfi_*` directives inside (`parse.rs:289-349`), and its `.amdhsa_kernel`
block of numeric settings (`parse.rs:351-382`). The settings `user_sgpr_count`,
`user_sgpr_kernarg_segment_ptr`, `system_sgpr_workgroup_id_{x,y,z}`, `system_vgpr_workitem_id` and
`group_segment_fixed_size` are required; any other enabled SGPR input and `wavefront_size32` are refused
(`A/eval/launch.rs:148-172`, `:247-276`). Volta writes the argument pointer, the enabled workgroup ids
and `v0`; the dispatch and queue pointers, the dispatch id and preloaded arguments stay unwritten, the
last because the compiler's own prologue loads them (`A/eval/launch.rs:174-202`).

## Laying out the real launch

- **Arguments are bytes.** Volta knows no argument metadata. Write the whole segment as the runtime
  does: each explicit argument at the offset the ISA's `amdhsa.kernels` `.args` gives it, the hidden ones
  (`hidden_block_count_*` the grid, `hidden_group_size_*` the block, `hidden_grid_dims`,
  `hidden_dynamic_lds_size`) at theirs, zeros to a 64-byte multiple because compiled kernels over-read
  the segment with wide scalar loads (`A/eval/scalar.rs:24-37`), then emit it as `int` words with `ptr`
  where an array's base sits. This is `KernelLaunch` (`_launch.py:84-108`, `:187-205`).
- **Every dereferenced address is in an array.** A pointer left 0 or written as its device address makes
  the first access abort. A by-value struct is its words; a pointer inside it still needs an array.
- **A pointer into an array is two `int` words.** `ptr` is only the base; the low and high words of
  base plus offset reach the interior, and need the base `_volta.py` assigns.
- **One array per region.** Two views of one tensor are one array with two pointers; declaring them
  twice either overlaps (refused) or, laid out apart, hides that they alias.
- **Extent and gap.** Give each array the bytes the launch owns and an explicit base followed by a gap
  (`_volta.py:108-118`): flush against a neighbour, an overrun reads or writes the neighbour and passes.
  VR6 reads the gap as "just past an array" (`_volta.py:52-58`).
- **Element width.** For a tensor whose elements are not 4 bytes or bf16, declare its bytes as words
  (`i32`, the byte count over 4, rounded up) and keep the true byte extent for VR6. That gets the launch
  accepted; the kernel's byte loads and fp8 instructions are then Volta's limit (stops.md).
- **`kind` by what the kernel does.** `in` for what it reads, `out` for what it writes, taken from the
  contract or from the run, not from whether the tensor is new to the extractor.
- **`contents` for integer data.** Indices, lengths, tables and flags the kernel addresses or branches
  on must be concrete, at any size and width: a 64-bit element is two words, low first.
- **Grid, block, LDS.** The numbers of the actual launch call, never a default.

## How upstream builds them

`external/amd/` at master: every script lays the argument bytes out from the compiled kernel's own
metadata, as above.

- **AKLR** (`aklr/build.py:281-345`): the case's arguments in order, hidden arguments, zero padding to 64
  bytes; a null pointer is 8 zero bytes; a Triton integer argument equal to 1 is a constexpr and takes no
  bytes (`:274-278`). Arrays have `dtype` `f32`, `bf16` or `i32` only (`aklr/cases.py:34-40`).
- **FlyDSL** (`flydsl/extract.py:147-219`): after each tensor's pointer, its dynamic layout in the
  by-value bytes that follow: shapes as i32, then the non-unit strides as i64. Grid and block are written
  by hand per case.
- **Triton** (`aiter/triton/make_launch.py:1-11`, `triton/README.md`): runtime arguments, then the
  `global_scratch` and `profile_scratch` pointers (null), then the hidden ones; block is `num_warps` × 64
  and `dynamic_shared_bytes` is `metadata.shared`.
- **HIP**: a by-value struct argument is listed as flat words (`volta_amd_analysis/README.md`).
- **What upstream leaves out of AKLR** (`aklr/README.md`): fp8 and mxfp4 kernels, integer outputs on
  LDS atomics, kernels that pack or round with integer operations on the data, and the split-K paths
  that wait on flags other workgroups raise.
