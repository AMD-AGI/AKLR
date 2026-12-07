A catalogue is JSON for `python3 -m fuse_kernel chains --catalogue FILE` and `segments --catalogue FILE`: kinds of
kernels read from source, which override the kinds guessed from names, and the names that tell a segment's kind.

{ "model": "<model line, framework, version>", "read": "<source trees and commits the kinds were read from>",
"segments": {"<label, e.g. moe>": "<regex on kernel family names>", "<attention>": "<regex>"}, "kernels": { "<regex
matched with re.search against the kernel FAMILY name>": {"kind": "heavy" | "whole" | "each" | "once" | "collective",
"why": "<one line, with file:line if read from source, or (inferred)>"} } }

- The family name is the kernel's own name without shape and tuning suffixes, as the trace tools print it (e.g.
  `dynamic_per_group_scaled_quant_kernel`, `_gemm_a16_w16_kernel`, `mfma_moe1_silu_mul_afp8_wfp4_fp8`); anchor the
  regex (`^...$`) unless a prefix match is meant. First match wins, so put specific patterns first.
- heavy: the kernel's output is split over many workgroups (a GEMM or GEMV however small, attention, MoE expert
  stages, a logits kernel). whole: it needs whole rows of what came before it (a norm, top-k, sort, a quantizer
  that scales per group or per row, a reduction of split parts, a merge). each: element by element (casts,
  activations, adds, gates, copies, a RoPE, a per-token cache write).
- Two more kinds, catalogue only. `once`: light work that may run once per call, not once per workgroup (it
  writes state that outlives the call: a KV cache, a recurrent state; or it sums a bank into the stream), unless
  the write is of the kernel's own share of a heavy kernel's output (then `each`). `collective`: a kernel that
  reads other ranks' memory under a name the tools do not know as a collective; the chain is cut there.
  Say "layer-invariant" in `why` where it applies; the tools do not read it, the page does.
- The family name of a kernel is what `chains` prints for it; for a raw name:
  `python3 -c "from fuse_kernel import chains; print(chains.family('<name>'))"` from `harness/scripts`.
- A value may be just the kind as a string. Only list kernels whose kind you read from source or that the report
  states; mark the rest (inferred) or leave them out. Cross-GPU collectives are not listed (the tools cut chains
  at them).
- `"segments"` is optional and ordered: a segment (the kernels between two collectives) gets the first label
  whose pattern matches one of its kernels, `other` when none does. Name the kernels only that segment launches
  (the expert stages, the attention kernel): a router GEMV that an indexer also calls puts index layers in the
  MoE's row. Without the table `segments` guesses from names (`moe|expert` and `mla|attn|attention|...`).
- `"floors"` is optional and ordered, for `gaps`: `{pattern: floor}`, the first match winning. A pattern
  `before>kernel>after` matches a kernel site's three families each on its own (an empty part matches anything);
  one without `>` matches the family alone; `raw:<expression>` matches the site's raw kernel name, which keeps
  the shape or tile a family drops (one `kernel_gemm` family ran four FP8 linear shapes in Qwen3.8: give each its
  own floor by its raw name). A floor is a call's bytes and work at the served rows:
  `{"mb": weights read a call, "kb_per_row": read a row, "gflop_per_row": ..., "dtype": "bf16|fp8|fp4",
  "scenario": "<the op's scenario directory there>", "why": "..."}`, or for experts `{"experts": E, "top_k": k,
  "mb_per_expert": ...}` (the experts a call reads at uniform routing: served routing reads fewer, so this floor
  is high: a request's verify rows share most experts; give `"experts_hit"` once the served count is known).
  `"fold": true` for a kernel that stores partials and folds them across CUs (split-K, a fused front): 4.5 us
  more, a wait the bytes do not shrink. `"stages": n` for n dependent stages in one launch (1.5 us a hand-off).
  Every floor has an empty kernel's 1.6 us, and one that streams 2 us or more its slowest workgroup's 2.5 us;
  count bytes a kernel reads twice (token rows each column tile reads again) in `kb_per_row`. Read the shapes off the model's config and the recipe's parallelism (a rank's shard), and give
  `scenario` where the family runs at several shapes (AKLR's `gemm`): without it `gaps --shepherd` cannot name
  the site's schema.
