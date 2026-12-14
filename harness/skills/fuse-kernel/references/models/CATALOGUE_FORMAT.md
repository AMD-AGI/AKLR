A catalogue is JSON for `fuse_kernel gaps` (which needs one), `chains`, `segments`, `stretch` and `seams`
(`--catalogue FILE`): kinds of kernels read from source, which override the kinds guessed from names, the names
that tell a segment's kind, and the `floors` gaps prices against (a floor may carry `rows`, where a site's calls
see other rows than the step's: a draft model, a batch-axis op; and `experts_hit` as `{rows: experts}`, the
experts serving reads at each row count, from `fuse_kernel hits`). `fuse_kernel catalogue` drafts one.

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
- `"lines"` is optional and ordered, for `price`: `{line: regex on the family name}` puts a family in a line of
  work (`whole layer`, `experts`, `attention`, `dense`, `collective`, `light`) whatever its kind and name say: a
  quantizer whose name does not say so (vLLM's MXFP8 activation quantizer is a Triton function named `_kernel`),
  an indexer's top-k the attention pattern misses. Without it a heavy kernel goes by the `segments` patterns
  (experts, attention, else dense), a kernel named `quant` right before a heavy one with that one, the rest is light.
  A name `<line>/<part>` (`dense/gemm`, of whole layer, experts, attention or dense) makes a part of a line: priced
  as its line, the line's floor spread over the line's and its parts' time, a row of its own. Split a line by who
  takes it (one GEMM kind and its quantizer, a norm kernel, the head), or a wide line reads as one team's room.
- `"floors"` is optional and ordered, for `gaps`: `{pattern: floor}`, the first match winning. A pattern
  `before>kernel>after` matches a kernel site's three families each on its own (an empty part matches anything);
  one without `>` matches the family alone; `raw:<expression>` matches the site's raw kernel name (the one it
  launches most often, which gaps prints as "<family> here is <raw>"), which keeps the shape or tile a family
  drops (one `kernel_gemm` family ran four FP8 linear shapes in Qwen3.8: give each its own floor by its raw name).
  A floor is a call's bytes and work at the served rows:
  `{"mb": weights read a call, "kb_per_row": read a row, "gflop_per_row": ..., "dtype": "bf16|fp8|fp4",
  "scenario": "<the op's scenario directory there>", "why": "..."}`, or for experts `{"experts": E, "top_k": k,
  "mb_per_expert": ...}` (the experts a call reads at uniform routing: served routing reads fewer, so this floor
  is high: a request's verify rows share most experts; give `"experts_hit"` once the served count is known:
  a number, or `{"<rows>": count, ...}` at several row counts, linear between two of them and past the ends
  the nearest one's share of uniform routing's count; `fuse_kernel hits` counts them
  from a `serve_trace.sh --capture`). With no capture, bound it by the stage's time: the experts its measured time
  can read at HBM_READ is the most it reads (Kimi-K3's m16 down stage: 17.4 us, at most about 150 of 0.73 MB);
  mark the number (inferred). `"rows": n` prices a site whose calls see other rows than the step's (a batch-axis
  op, a draft model).
  `"fold": true` for a kernel that stores partials and folds them across CUs (split-K, a fused front): 4.5 us
  more, a wait the bytes do not shrink. `"stages": n` for n dependent stages in one launch (1.5 us a hand-off).
  `"remote_kb_per_row": x` for the KB a row a rank writes to its peers (an all-reduce, an exchange): they go at
  the xGMI write roof (330 GB/s a rank, 8 MI355X), and the hand-off across the ranks adds 2.5 us. An 8-rank
  two-stage all-reduce writes 2 x 7/8 of a row's bytes (Kimi-K3's MoE tail, 10752 bf16 a row: 37.6 KB; 9.8 us at
  64 rows, 13.3 measured in a graph replay). A collective is a site of its own between the chains it cuts: its
  time is its fastest tenth of calls (the slower ones wait for another rank, and the profiler stretches that),
  at most 3x its family's (Kimi-K3 vLLM's first all-reduce of a step waits 2.7 ms at every call).
  A floor is the bytes' time, never under an empty kernel's 1.6 us: a kernel that streams hides its launch (Kimi-K3's
  served traces: a 22 MB weight read in 3.84 us against 3.36 of bytes, 51 MB in 7.92 against 7.80), so a kernel
  well over its bytes is not done. Count bytes a kernel reads twice (token rows each column tile reads again) in
  `kb_per_row`, and the bytes it writes (a row's output, a state): `kb_per_row` is all a row moves. Read the shapes off the model's config and the recipe's parallelism (a rank's shard), and give
  `scenario` where the family runs at several shapes (AKLR's `gemm`): without it `gaps --shepherd` cannot name
  the site's schema.
