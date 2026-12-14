# Techniques: which one removes the launch, where it is taught, a kernel that does it

Paths: `kb/` is the kernel optimization book, `harness/skills/kernel-optimization-book/`; `G/` is
`aklr/plugins/aiter/provider/gemm/impls/flydsl/`; `FM/` is `aklr/plugins/aiter/provider/fused_moe/impls/flydsl/`. A
kernel's source is `kernel.sources[].content` of its schema JSON. Numbers are the knowledge base's own; the KB
pages carry the evidence.

## Read first, in this order

1. `kb/SKILL.md`, Stop: bounded waits, per-call scratch, compile outside capture, the timer floor (on main: Rules
   that hold everywhere; the timer floor is `pitfalls/profiled_timer_floor.md`).
2. `kb/flydsl/kernels/flydsl_authoring_method.md`: count launches first, when fusion pays, silent failures.
3. `kb/patterns/launch_floor_small_m.md`: the symptom page that leads to every launch-removal technique.
4. `kb/gemm/small_m.md` sections 1 and 4: what a node costs on each ruler; split-K fold rules.
5. `kb/gemm/wait_free_fold.md` with `kb/flydsl/gemm.md`, wait_free_fold: last finisher, launch tags.
6. `kb/attention/split_kv.md` sections 1-3: pricing a merge, the bounded wait, when last finisher loses.
7. `kb/moe/few_tokens.md` with `kb/flydsl/moe.md`, few_tokens: a worked prologue fold and its counter-signals.
8. `kb/gemm/epilogue.md` section 8, `kb/gemm/schedule_and_locality.md` section 6: pricing a fused epilogue.
9. `kb/gemm/correctness.md` sections 3-4: stress for anything one workgroup hands another.
10. `kb/flydsl/language/limits.md`: block dimensions above 256 lanes, merged barriers; build `flyc.compile`
    objects before capture (`kb/flydsl/moe.md`, grouped_host_autotune section 2).
11. For anything with stages or streams: `kb/gemm/grid_pricing.md` sections 1 and 4 (how many workgroups fit a
    CU for a VGPR count), `kb/triton/tuning.md` (cache bits against bytes in flight), `kb/patterns/memory_bound.md`,
    `kb/triton/moe.md` sections 2 and 5.3 (the MoE kernels' own page), `kb/gemm/correctness.md` section 7
    (inline asm loses the compiler's wait states), `kb/flydsl/debug-flydsl-kernel.md`, What the cache key sees
    (on a shared node develop with `FLYDSL_RUNTIME_ENABLE_CACHE=0`).

Then the nearest case page (`kb/cases/`): `fused_moe_interleave_swiglu.md` for MoE, `dsa_sparse_mla_8_heads.md`
for attention.

## Technique by what the chain looks like

Pages and reports cite a row as T1, T2, ...

| # | The chain has | Technique (tier) | Taught in | A kernel that does it | Where it stops paying |
|---|---|---|---|---|---|
| T1 | a quantizer, norm, cast, copy, routing sort or zeroing kernel right before a heavy kernel that reads its whole output per row | prologue: every workgroup redoes the cheap work for the rows it reads (A) | `kb/moe/few_tokens.md` 1-2; `kb/moe/grouped_sorted_tokens.md` 7; `kb/triton/numerics.md` 2 (quant recipe) | `block_fp8_linear` (below: a 1 x 128 quantizer in a dense GEMM); `FM/*model_dim7168_n_experts384_topk6_inter_dim384/` (the schema whose kernel holds `The token's rows are quantized to MXFP8 in LDS`) (token row quantized in LDS, then the GEMM); `FM/*inter_dim256/` (the schema whose kernel holds `PROLOGUE FOLD helpers`) (`g1_fold.py`: sort folded in) | the prologue is redone N / n_tile times and costs a workgroup about 1 us per 37,000 elements: pays at 1-16 rows, about even at 64 for K near 2000, not at 192 rows for K of 4096 and more ([method.md](method.md), What a prologue costs); wide grids (48-96 n-blocks a row): 80.7 against 45.7 us at 8 tokens; only live rows should be redone |
| T2 | an activation, gate, RoPE, cache write or quantize-and-emit right after a heavy kernel, on values one workgroup owns | epilogue (A) | `kb/gemm/epilogue.md` 8; `kb/moe/grouped_lowprec.md` 10; `kb/triton/gdn.md` 6 | `FM/*model_dim4096_n_experts256_topk6_inter_dim256/` (the schema whose kernel holds `y = _swiglu(sums[0][0], sums[1][0], LIM)`); per-token FP8 emit: `aklr/plugins/vllm/models/kimi_k3/attn_res/impls/flydsl/kimi_k3_attn_res_fp8_rows1_*/` (the schemas whose kernel holds `def _launch_for(`) | the workgroup must own a whole quant group and full K for its columns; the tile may pass 128 VGPRs; break-even on large shapes |
| T3 | a split-K or split-KV kernel followed by its reduce, merge, finish or combine | last finisher: the split that arrives last folds, in a fixed order (A+) | `kb/gemm/wait_free_fold.md`; `kb/gemm/small_m.md` 4; `kb/attention/split_kv.md` 3 | tag slots, the one to copy: `G/gemm_n2048_k7168/` (the schema whose kernel holds `each wave tags its slot with this launch`); counter: `G/gemm_n6144_k16384/` (the schema whose kernel holds `counts itself in, and the last to arrive folds all in split order`) (it zeroes its counters with `torch.zeros` on every call: do not copy that part); attention: `aklr/plugins/sglang/layers/dsa_backend/impls/flydsl/*n_heads8*/` (the schemas whose kernel holds `the top-k splits merge in the same launch through arrival words`) | the fold runs on one CU and pays for a hand-off of 1.4-1.9 us: two kernels built this way won 0.4-0.5 us at 1-2 rows and lost from 4-8 rows ([method.md](method.md)), and a combine that reads tens of MB back is priced by its time (SKILL.md step 5); the committed attention kernel named here is slower than the two-launch one at every row below 32; count what the finisher reads, and let every wave fold one slice instead of one workgroup folding all |
| T4 | a norm, top-k or row quantizer after a heavy kernel, over the whole output | last finisher does it alone (A+) | same pages; [method.md](method.md), What a hand-off costs | none committed; a one-launch `mla_qkv_a_norm` built this way won at 1 row and lost from 4 | the finisher reads the whole output on one CU (about 0.6 ns a value): pays at 1-2 rows of a wide row |
| T5 | two heavy kernels, the second reading the first's whole output | staged launch with bounded waits and a hand-off (B) | `kb/attention/split_kv.md` 2; `kb/gemm/correctness.md` 3-4; `kb/communication/ep_dispatch_combine.md` | `G/gemm_n3648_k7168/` (the schema whose kernel holds `Wait for the mask to fill, bounded`) (bounded fold); `aklr/plugins/aiter/provider/mhc/impls/flydsl/mhc_fused_post_pre_has_norm_weight_hidden_size7168/` (the schema whose kernel holds `_FWAIT_TICKS = 2000`) (`k_fused`: finisher workgroups poll tags for at most 2000 ticks and redo the producers' work on a timeout; up to 4 rows); `aklr/plugins/vllm/models/kimi_k3/latent_moe/impls/flydsl/kimi_k3_latent_moe_tail_*/` (the schemas whose kernel holds `class _Mailbox:`) (tagged mailbox); `aklr/plugins/aiter/provider/mega_moe/impls/flydsl/mega_moe_ep_size8_*/` (the schema whose kernel holds `at up to 256 tokens a rank`) | a stage boundary costs 1.3-1.9 us, a launch 1.6: GLM-5.2's MoE in one launch (MXFP4 and FP8, two kernels) won 0.1-0.4 us at 1 row, tied at 2 and lost from 4 ([method.md](method.md), What a stage boundary costs); it cannot pay once the call is bound by its weight stream; residency cannot be promised: every wait is bounded (2000 `s_memrealtime` ticks) and hands its share off; the mailboxes of the kernels named here serve a few producers per consumer, not 96-288 (Rules, many producers) |
| T6 | independent small kernels | role-split grid: phases share a launch by workgroup id (A) | `kb/triton/moe.md` 3; `kb/cases/fused_moe_shuffled_16x16.md` | see the case page | wave roles need equal `s_barrier` counts (`kb/flydsl/language/limits.md`) |
| T7 | a `zero_()`, `torch.zeros`, cast or placeholder node | a launch tag in place of the zeroing; `torch.empty`; zero inside the heavy launch | `kb/gemm/wait_free_fold.md`; `kb/attention/measurement.md` | the wait-free folds above | a 32-bit tag repeats within a queue: use the 62-64-bit hash |
| T8 | several GEMMs on the same input | one GEMM on weights concatenated at load | no KB page | SGLang's own merged front weights (Kimi-K3 `_front_w`) | a repack per call loses (`kb/cases/bf16_glm52_wide_n.md`); the kernel may not cache it |
| T9 | several light kernels in a row with no heavy kernel between them (a norm, a RoPE, a cache write; a gate and its apply) | one light kernel (A) | `kb/moe/grouped_host_autotune.md` (one device kernel in place of a torch-op chain: about 31 us to about 9) | `sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py` (norm, RoPE and cache insert) | each writes its own memory; what was the order of two writes becomes one kernel's order; a run splits into one kernel per consumer (query side, key side); dead kernels (an output nobody reads on this path) and constants (a 0-dim fill, the same in every layer) are removed by the route, not by a kernel; a kernel that writes state needs its ownership rule, padding rows and distinct slots in the contract, and an op that only writes state still has an output; map the run with the kernels' raw names (template, functor, argument types), not the family name, which merges three different torch ops |
| T10 | a small kernel launched once per layer whose inputs do not depend on the layer (a compare, lengths plus a constant, a plan) | compute it once per step and pass it down: a framework-side change, not a kernel | no KB page | - | the framework must own the hoist; a cache keyed on a tensor that is rebuilt every layer never hits |
| T11 | two heavy stages split the same way (per route, per head) | both stages in one workgroup | no KB page | SGLang's `kda_fused_decode_gfx950` (outside this repository) | a route's GEMM on one workgroup is too slow at few tokens; price it before writing it |
| T12 | a collective between a producer's last kernel and a consumer's first (a seam) | the producer's epilogue stores its result to each peer's mapped buffer; the consumer's prologue sums the slots in the stock all-reduce's order and goes on with the residual, the norm, the quantizer (C) | [reference_paths.md](reference_paths.md) (the NVIDIA paths' largest fusion); no KB page | on HIP, in part: aiter's all-reduce + RMSNorm (+ FP8 quant), SGLang's `all_reduce_mhc_hip` (all-reduce + mHC post, TP4, up to 8 rows), the mono kernels' peer buffers | traffic grows with ranks x rows: a two-stage form from about 64 rows; a wait for the slowest rank is left whatever is folded |
| T13 | a stage that ends in work only its consumer needs (a MoE finalize before an all-reduce, a quantizer before a GEMM in another function) | a typed hand-over: the producer returns the unfinished intermediate and the consumer finishes it, as two ops whose contracts agree | [reference_paths.md](reference_paths.md) | SGLang on gfx950: a producer that emits its consumer's FP8 operand (`deepseek_v4_gfx95_dense.py`) | both routes have to serve or neither: the pair needs one predicate |
| T14 | a replicated GEMM after a collective (every rank computes the same wide output) | each rank computes its 1/TP of the columns and the result is gathered | [reference_paths.md](reference_paths.md) | none on HIP | the gather is a collective of its own: it pays when the GEMM is bandwidth-bound (Kimi-K3's up-projection: 17 us at 128 rows) |

## Worked example of T1: a quantizer folded into a GEMM

`block_fp8_linear` (an op across SGLang's `aiter_w8a8_block_fp8_linear`, built and measured, never merged: no AKLR
tree holds it, so what follows is the record, not code to open): aiter's 1 x 128 group quantizer and the FP8
block-scale GEMM in one FlyDSL launch, no KB page behind it yet. Replay us per call at 1 / 16 rows, the chain (2-3 launches) against the kernel:
6.1 / 6.7 against 2.1 / 2.9 on a 2048 x 2048 weight, 7.1 / 9.2 against 2.9 / 5.1 on 2624 x 6144; it wins at every
row count from 1 to 64 on eight shapes. What made it work, in the order it was found:

- **Price the repeated producer.** The kernel is neither streaming nor launch-bound: about 1.1 us of fixed cost,
  then the busiest CU's quantizer instructions and its requests for activation lines. So about one workgroup per
  CU, and row tiles as separate workgroups (2048 x 2048 at 32 rows: 3.07 us against 4.10 with both row tiles in
  one workgroup).
- **The producer's layout need not be the consumer's.** Quantizing in MFMA operand order reads 16 bytes from four
  lanes of a row and requests every activation line twice. Eight lanes loading one whole 128-byte line, the bytes
  and scale relayed through a wave-private LDS area into operand order: 6144 x 2048 at 16 rows 4.09 to 3.18 us,
  2624 x 6144 at 16 rows 7.9 to 5.0.
- **Pack lanes when rows are few.** Below 16 rows several quant groups share one pass: 2048 x 2048 at 1 row 2.84
  to 2.07 us.
- **Matching an existing kernel bit for bit** (here SGLang's HIP kernel, which the op's baseline runs for some
  shapes): only the K order of the partial sums changes bits, so the tile table carries "partials per wave" apart
  from "waves"; the compiler's contraction of `acc += p * s` to FMA (the first one onto +0.0 included), the full
  division for `1.0f / x`, and the float-to-BF16 rounding have to be reproduced; swapping the MFMA operands does
  not change bits.
- **FlyDSL 0.4.0:** a max on bit-cast values needs `fastmath<nnan>` or it gets a canonicalizing max per operand;
  `cvt_pk_fp8_f32`'s old operand should be undef, not zero; `flyc.compile[hints](fn)` without arguments returns
  the jit function (the slow path on every call); `flyc.compile(fn, null pointers, ...)` compiles without
  launching.
- **Nontemporal weight loads** win when the weight is cold and lose in a hot replay after a kernel that read the
  weight with cached loads: tune tiles on the clock that matches serving (cold between a layer's calls).

SGLang's HIP kernel `sglang/kernels/ops/gemm/smallm_fp8_blockscale_gfx950` is the same idea in the consumer's
layout; the FlyDSL kernel takes 0.47-0.91 of its time.

## Rules for a fused kernel

- One launch per call. No zeroing launch and no reduce launch: a counter or tag word lives in the call's own
  `torch.empty` scratch and is validated by a launch tag (`dispatch.id` and `queue.ptr` hashed to 62-64 bits).
  Make the tag odd by a shift, never by setting bit 0: `(dispatch.id ^ (queue.ptr << 17)) | 1` gave dispatch ids 2k
  and 2k+1, two calls in a row on one stream, one tag, and the second call read the first one's flags as its own
  (MiniMax-M3.1's MoE in one launch: right on repeated inputs, whose stale intermediate was the same; wrong on the first
  call of new ones, -705 dB at 96 rows; `opcheck --stress` caught it); `((dispatch.id << 1) | 1) ^ (queue.ptr << 20)`
  passed it. dispatch.id itself counts up a launch, eagerly and in a graph's replays (a probe: 1, 2, 3, 4; replays 9,
  0xd, 0x11; another stream's queue from 0).
  Where the kernel's language reaches neither (Triton, gluon) and the op already has a next launch, fold the split's
  partials there: no tag, no wait, no launch added (Kimi-K3's SGLang MoE front at 128 rows; the op's own m16 path).
- Size the rows to the model, not to the kernel you started from. A kernel that tiles (query, head) into rows of a
  fixed head count pads what the model lacks: Kimi-K3's MLA verify ran 96 heads in rows of 128. Lowering the
  head count alone (fewer rows of 128) won 1.05-1.14; rows of the 96 heads one query has (the value GEMM 25%
  smaller, the grid filling the CUs again) won 1.15-1.27 (round 27).
- Nothing waits without a bound. A fold that polls is right only while every workgroup is resident, which a
  kernel cannot promise (another stream, another kernel holding CUs): bound the wait and hand the share off, or
  use the last-finisher form, where nobody waits.
- What one workgroup publishes for another goes out with `sc0 sc1`, is acknowledged (`s_waitcnt vmcnt(0)`) before
  it is announced, and is read after the announcement; monotonic ordering on the swap, not `acq_rel` (23.3 against
  12.9 us). A faster form that needs no acknowledgement between data and announcement: first overwrite the slots
  with a word no data can hold, then store the data, and announce once the overwrite was acknowledged; a reader
  that sees the announcement reads the marker or the data, never old scratch, and folds again while any word is
  still the marker (4.09 against 4.56 us at 1 row on the sparse-attention kernel).
- A `whole` kernel between two heavy ones (a top-k between a router and the experts) is not handed over as its
  result: hand over its inputs in tagged slots and let every consumer redo it (0.08 us a rank for top-8 of 256);
  both one-launch MoE kernels ended there after building route hand-offs first.
- Many producers, one consumer (a MoE's down stage reads 72 activation groups a token): the consumer polls one
  pilot slot with one lane, then loads everything and accepts it only if every launch tag matches, moving the
  pilot to the first stale slot; no arrival counter (192 arrivals on one atomic word took 4-6 us). On a timeout
  the waiter marks its task, sets a `gone` word for its stage, looks once more, and either takes the mark back by
  compare-and-swap or exits; every producer reads the `gone` word after it publishes and runs the marked tasks
  it claims by compare-and-swap.
- Stages of one launch share the memory rate: hold a later stage's weight requests until the stage it waits for
  has published its first result, with a bound (20.7 to 19.2 us at 4 rows on one MoE kernel). A hold is a delay,
  never a condition of the result.
- Count residency before choosing the workgroup: VGPRs x waves against the grid. A waiting workgroup holds its
  slot (161 VGPRs in four-wave workgroups: 768 resident of a grid of 1536-2784). A grid that holds every CU while
  it waits also starves what the framework runs beside it on another stream: Kimi-K3's latent-MoE tail on vLLM,
  listed up to 128 rows, spun on all 256 CUs and crowded out the shared experts (c8 -2.5%, c16 -1.4% end to end).
- Read a weight coalesced where its stream is below the GPU's bandwidth: a quad reads 64 contiguous bytes of one
  row and `ds_bpermute` moves them to the MFMA's lanes; results go back the same way. Loading an operand straight
  into the lanes that hold it puts a quad's four lanes on four rows, about a quarter of the coalesced rate
  (DeepSeek-V4.1's wo_a at 48 rows: 5.4 us, 3.95 coalesced). Coalescing took 1.3-1.8 us off a 48-96-row tail and
  cost 4-9% on kernels already at 5.5 TB/s.
- Give each flag its own 256 bytes when many waves poll it, and let a wave wait only for the blocks its share of
  k reads, not for all of them behind a barrier: 64 flags 8 bytes apart sat in 4 cache lines on one memory
  channel, and spreading them cut a hand-off by 0.5-0.8 us.
- A second wave on a CU cannot get ahead of that CU's loads in flight: put a stage everything waits for on
  workgroups that issue no weights before it is done.
- Where rows share inputs (a request's verify rows share their keys), give them one workgroup or one XCD so the
  shared bytes are read once: sparse decode in one launch, with an in-launch combine of fp16 partials and a
  power-of-two scale, beat split plus reduce 1.3-1.5x (DeepSeek-V4.1) and 6-10x (Qwen3.8's compact-then-scan
  path).
- Nontemporal weight loads (`sc0 nt`) are decided per row count: they pay when the call's weights do not fit the
  L2s (4 MiB per XCD) and no other token re-reads the same tiles on the same XCD (`kb/triton/tuning.md`); on one
  kernel they won for one stage at 2 rows, for another at 3, and cost 0.2-1.2 us everywhere else.
- A time mark inside a kernel (`s_memrealtime`) needs a scheduling barrier on both sides, or pure ops move past
  the read.
- A fold adds the parts in a fixed order when the contract compares bitwise.
- Merged kernels must write disjoint memory: `s_barrier` does not order global stores, and a write moved into
  an earlier launch has broken state on half the inputs before (`kb/triton/gdn.md`).
- Compile before graph capture; launch the `flyc.compile` object, not the `@flyc.jit` function. FlyDSL's compile
  cache keys on the scalar values a kernel closes over: a configuration object in the closure silently reuses
  another build's binary, so pass tile parameters as scalars. Python `for` and `if` inside a `@flyc.kernel` body
  become control-flow ops of the kernel: keep build-time loops in helper functions.
- A hand-off is read with `sc1` loads: a plain or `sc0` load can be served stale from the per-CU cache, and a fold
  that looks before it publishes through such loads never completes. Read the hand-off's data with `sc1` loads too rather than
  an acquire fence a consumer workgroup: a fence at agent scope is a `buffer_inv sc1` of the XCD's L2, and one a down
  tile (about 1000 a call) took 19.6 of the 23.8 us a MoE fold lost at 64 rows. The data itself goes out written
  through (`sc0 sc1`): with plain stores the same fold read 0.4-0.8 dB, the lines left in the producer's L2.
- Number the workgroups so that each XCD takes one run of adjacent tiles whose share of the weight fits its L2
  (4 MiB): on a 2624 x 6144 BF16 projection that was 3.52 against 3.09 us.
- The scaled FP8 MFMA's operands (16x16x128 with block scales, gfx950; probed with single nonzero bytes): lane
  group j's byte p is k = 64 (p // 16) + 16 j + p % 16, and the scale of the m-th 32-k block is lane group m's
  scale byte. A row-major weight therefore needs no repack: each lane reads its row's 16 bytes at k = 16 j and
  at 64 + 16 j, and the scale byte of block j.
- A power-of-two scale (MXFP8's ue8m0) comes from the amax's bits, with no division and no log2: 448 is
  1.75 x 2^8, so the exponent is the amax's minus 8, plus one where its mantissa is past 1.75; bitwise equal to
  sglang's Triton quantizer on 24576 codes.
- A baseline follows the framework's own kernel choice by row count (DeepSeek-V4.1's wo_a is a GEMV at 1 row,
  split + reduce at 2-8, `torch.bmm` above): read the dispatch before timing against "the" kernel.
- AKLR's kernel rules hold as for any kernel (entry `run`, outputs in place, scratch per call, nothing kept from
  one call's arguments to the next).

## Stress

Anything one workgroup hands another needs: 200 calls alternating two inputs in one process; the scratch prefilled
with random words before each call; a run on a stream limited to 16 and to 64 CUs (`opcheck --stress 200` does these
and graph replays and two streams at once, through AKLR's builder, outputs bitwise against the first call;
`driver.py --stress` for forge tasks). A forge's pick also takes `opcheck --stress 200 --schema <the start's file>
--kernel <the pick>` over every row before it is handed on: bits that differ where the start's held fail it, within
the contract or not, and where the start's differ too (an atomic sum's order) a row 3 dB further from its first call
than the start's worst fails it (MiniMax-M3.1's DSpark draft attention: the pick put each request's fifth query row
at 29.1 dB on some calls at 16 and 48 requests, signs flipped, a 20 dB bound passing it and its total SQNR 36.5 dB;
the skeleton it started from gave the same bits every call). Row counts that are not powers of two; all-zero rows
and one huge value per quant group for a fused quantizer. A CU-limited stream may never exercise the hand-off (16
and 64 CUs starved nothing on one kernel; 4 and 1 did): count the hand-offs each call takes, and add two builds of
the kernel, one with the wait set to zero (the hand-off path on every call) and one that delays the data behind its
announcement, with a control build (the safeguard removed) that has to come out wrong.
