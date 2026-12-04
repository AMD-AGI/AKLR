---
title: "A decoder layer in one call, FlyDSL (GLM-5.3 under SGLang at TP8: model dim 6144, fp8 linears, sparse attention over a top-2048, 256 experts or a dense MLP), 1–8 rows — one launch a rank: 256 resident workgroups walk 12–19 stages, hand on through launch-tagged mailboxes and sum over the 8 GPUs through mapped peer buffers; stored 1.915–3.483"
kind: case
ops: [decoder_layer, mla, attention, moe, fused_moe, norm]
dtypes: [fp8, bf16, fp32]
regimes: ["rows 1-4 (each routed expert streamed alone)", "rows 5-8 (the rows' experts each once)", "keys a row up to 4096, 100032 and 500032 (with the index)"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over what SGLang runs for the layer on aiter and its custom all-reduce, as stored with each kernel, one run per kernel", value: "MoE layer given its top-k: 3.275–3.483 at 1–2 rows, 2.637–2.865 at 3–4, 2.043–2.507 at 5–8 (48.7–102.0 µs); MoE layer selecting its top-k: 3.168–3.239, 2.592–2.861, 2.096–2.399 (68.0–124.0 µs), and 2.858–3.126 at 1 row and 2.067–2.566 at 4 rows with 100032 and 500032 slots (71.5–133.0 µs); dense layer selecting its top-k: 3.069–3.169, 2.434–2.709, 1.915–2.262 (62.3–101.0 µs), and 2.817–3.102 and 1.926–2.356 (64.1–118.0 µs)", gpu: MI355X, workload: "8 ranks, model dim 6144, 8 heads a rank, top-2048, 256 routed experts of intermediate dim 256 and a shared one or a dense MLP of intermediate dim 1536, an fp8 or a bf16 KV pool of 4096 slots, 1–8 rows; with the index also 1 and 4 rows at 100032 and 500032 slots", date: "2026-12"}
  - {metric: "speedup over what SGLang runs for the op on aiter and its custom all-reduce or all-gather, as stored with each kernel, one run per kernel", value: "LM head 1.431–1.521 (52.3–58.8 µs); NextN entry 3.265 at 1 row falling to 2.207 at 8 (18.6–28.6 µs); embedding 1.454–1.666 (11.3–12.2 µs)", gpu: MI355X, workload: "8 ranks, model dim 6144, 19360 vocabulary rows a rank of 154880, 1–8 rows", date: "2026-12"}
---

# A decoder layer in one call: FlyDSL, model dim 6144, one launch a rank on 8 GPUs (TP8)

A whole GLM-5.3 decoder layer as one launch on each rank of a TP-8 group, 1–8 rows, from the input RMS norm to the
stream leaving the layer, both sums over the 8 GPUs included. Nine kernels on one text: MoE layer given its
top-2048, MoE layer selecting it, dense layer selecting it, each for an fp8 or bf16 KV pool; and the embedding, the
NextN entry projection and the LM head. 12 to 19 stages walked in order by 256 persistent workgroups, handing on
through launch-tagged mailboxes. Built on [cases/mla_qkv_a_norm_gluon_hidden6144](mla_qkv_a_norm_gluon_hidden6144.md),
[cases/dsa_indexer_prepare_gluon_dim6144](dsa_indexer_prepare_gluon_dim6144.md), [cases/dsa_sparse_mla_8_heads](dsa_sparse_mla_8_heads.md),
[cases/fused_moe_shuffled_16x16](fused_moe_shuffled_16x16.md), [cases/rmsnorm_triton_hidden6144](rmsnorm_triton_hidden6144.md).

| File under `sources/decoder_layer_one_call_flydsl_dim6144_tp8/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (14 files, entry `kernel.py`: `run`, `run_index`, `run_dense`, `run_head`, `run_entry`, `run_embed`; the shapes in `config.py`, the layer in `fused_layer.py`) | FlyDSL, a decoder layer (MoE or dense MLP, sparse attention given its top-2048 or selecting it) in one launch a rank at TP8, model dim 6144, with the head, NextN entry and embedding; 1–8 rows | 5,055 |

## Applies when

- **Op.** With x = RMSNorm(`hidden_states`): `q_a`, `latent`, `k_pe` = qkv_a(x) (2048 + 512 + 64); `q_nope`, `q_pe` =
  q_b(RMSNorm(`q_a`)), 192 + 64 for each of 8 heads; `q_pe`, `k_pe` rotated in pairs (2i, 2i + 1); each row writes
  RMSNorm(`latent`), `k_pe` at its slot of the KV pool. Each head scores (`q_nope` · w_kc, `q_pe`) · row ×
  `sm_scale` over the pool rows its 2048 top-k slots name (−1: none); latent × w_vc (256 a head) goes through
  o_proj; the stream is `hidden_states` plus the 8 ranks' o_proj outputs. On RMSNorm(stream) a MoE (bf16 router
  logits, top 8 of 256 by sigmoid score plus correction bias, weights renormalized × `routed_scaling_factor`, the
  shared expert at weight 1, each down(silu(gate(x)) · up(x))) or a dense MLP (intermediate 1536 a rank); `out` is
  the stream plus the 8 ranks' MLP outputs. Sums over ranks in rank order. Every fp8 linear takes its input as
  bf16 quantized per 1 × 128 to E4M3 at amax / 448, against 128 × 128 block-scaled weights.
- **With the index.** The indexer of [cases/dsa_indexer_prepare_gluon_dim6144](dsa_indexer_prepare_gluon_dim6144.md)
  (wk and wq_b fp8 here) stores each row's key into the index-K cache; each row scores its `seq_lens` keys through
  its page table (Σ heads weight × relu(q · k) × key scale) and `topk_indices` is the 2048 highest, or all of a
  shorter row's slots, then −1.
- **The three small ops.** Embedding: the ranks' lookups (19360 vocabulary rows each) summed, bf16. NextN entry:
  eh_proj(enorm(e), hnorm(h)), rank q computing 768 columns, every rank receiving all 6144. Head: hidden × the
  rank's 19360 LM-head rows, gathered into fp32 logits of 154880.
- **Operands.** `hidden_states`, `out` bf16 (rows × 6144); top-k int32 (rows × 2048); KV pool (slots × 576) E4M3
  without scales, or bf16; fp8 weights in aiter's 16 × 16 shuffled layout with fp32 128 × 128 block scales (experts
  257 × 512 × 6144 and 257 × 6144 × 256); index-K cache pages of 8448 bytes; head and entry weights bf16 row-major.
- **Baseline.** SGLang 0.5.23's `DeepseekV2DecoderLayer` on aiter with its DSA backend, replayed call for call: for
  a MoE layer given its top-k, fourteen operator calls and a cast (norms, fp8 linears, fused q absorb + RoPE + KV
  write, tilelang sparse attention, `rocm_absorb_v_bmm`, two fused all-reduce + RMSNorm, router, `biased_grouped_topk`,
  `fused_moe`); with the index plus SGLang's fused indexer (four launches by the baseline's
  own description). Head, entry, embedding: `torch.matmul`
  or the lookup with aiter's custom all-gather or all-reduce.
- **Left outside a call.** Slots, positions, page table, key counts; the top-k buffer between layers; the final
  norm before the head; sampling. A layer is its own call: the stream and the top-k pass from one launch to the
  next as tensors, and every call starts with its layer's input norm. Through SGLang's monokernel interface
  (sgl-project/sglang#43949) the op asks for 8 ranks and 256 resident workgroups.
- **Sizes.** Rows 1–8 of each of the nine at a KV pool of 4096 slots (index: 64 pages); with the index also 1 and 4
  rows at 100032 and 500032 slots. 88 sizes. 57 of the model's 78 layers are MoE given their top-k, 18 select it,
  layers 0–2 are dense.
- **Accuracy.** `bounded` for the layers: `out` SQNR ≥ 30 dB against fp32 (25 dB for the MoE layer with the index,
  where a near-tie slot moves the attention); KV rows to the pool dtype's tolerance; index keys to 2 absolute +
  0.25 relative (twice or half the scale accepted); the top-k as a set, a slot within 2⁻⁴ of the 2048th score's
  magnitude standing for another. The small ops `bitwise`. The check stored with each of the 88 sizes reads
  passed. FlyDSL 0.3.2 and aiter 0.1.21 or later; the versions the stored runs used are not recorded.

## Counter-signals

- **The head (1.431–1.521, 52.3–58.8 µs) and the embedding (1.454–1.666, 11.3–12.2 µs) are the weakest**, lowest
  at 1 row; none of the 88 sizes is under 1.05 *(field, E1)*. Both times are flat in the rows. Read, not timed:
  the head reads this rank's 19360 × 6144 bf16 weight, 237,895,680 B a call, and adds to the GEMM only the gather
  and the fp32 cast; the embedding copies at most 8 rows, leaving a launch and two rounds of stores and polls.
- **The speedup falls with the rows and with the keys a row scores**: 3.069–3.483 at 1 and 2 rows, 1.915–2.129 at
  8; with the index, 4 rows 1.926–2.105 at 500032 slots against 2.434–2.679 at 4096 *(field, E1)*. The MoE layer on
  a bf16 pool goes from 48.7 µs at 1 row to 102.0 µs at 8, the baseline (speedup × time) from about 168 to 213 µs
  (estimated). Nothing stored above 8 rows, between 4096 and 100032 slots, or at 5–8 rows with long key lists.
- **Every wait is inside the launch and ends only while all 256 workgroups are resident, on all 8 GPUs at once**
  ("with every workgroup resident every wait ends"). A workgroup's LDS is 87,360 B, 121,168 B with the index, more
  than half of a CU's 160 KiB (`../hardware/gfx950/memory_and_sync.md` §4.1), so the launch needs all 256 CUs. A
  stream limited to part of the CUs, or another kernel holding CUs, breaks that
  ([gemm/correctness](../gemm/correctness.md) §4, [attention/split_kv](../attention/split_kv.md) §2).
- **A wait that runs out computes on.** After 2²² polls it stores 1 into an error word that nothing reads and
  returns "whatever word is there"; the other ranks are not told. A row of more than 2²⁰ keys is such a case by
  design ("S's wait for its top-k times out").
- **No shape is checked.** The entries read the row count, top-k width, pool dtype and page-table width and take
  the rest from `config.py`; `topk` and `out_dtype` are not read; the layer does not refuse more than 8 rows (the
  small ops assert 1–8). `head.py` asserts nothing about `tp` (at 2 ranks every poll would run out; not run).
- **Every rank has to launch each kind equally often, on one stream**: a hand-off is matched by a per-rank,
  per-kind launch count on the device; the scratch is zeroed once and keeps earlier launches' words
  ([gemm/wait_free_fold](../gemm/wait_free_fold.md), launch-tagged slots).
- **The baseline holds a norm more than a middle layer, and a slower sum than serving**: it runs the input RMSNorm
  alone and still ends with the fused sum + RMSNorm whose output it drops; its sums take the custom all-reduce's
  copy-in path (buffers not registered). What either adds to the ratios was not timed.
- **Uncached memory stays allocated** (`alloc_uncached` frees nothing: by its comment, reused pages gave later
  kernels stale cache lines on MI355X): per layer kind a scratch of 5,261,056 B (MoE), 7,045,120 B (with the index) or 19,406,848 B (dense), a peer
  buffer of 9,830,400 B, rounded to 2 MiB granules, and with the index a score buffer of 128 MiB.
- **Not covered:** row-major fp8 weights, a TP size other than 8, more than 8 rows, a KV pool neither E4M3 nor bf16,
  the final norm, another model's shapes.

## Mechanism

**One launch, a plan of stages** (§ Code 1). One kernel per row count, top-k width, TP size, layer form and pool
dtype, on 256 workgroups of 4 waves. Every workgroup walks the plan (stage, tasks, base) in order, running task t =
(workgroup − base) mod 256, then t + 256, with a workgroup barrier after each; a stage's tasks start on the
workgroup after the previous stage's last. A task waits only for earlier stages' results, or for the task of its
own index on the other ranks. Stages: 12 (MoE given its top-k), 19 (MoE with the index), 18 (dense with the index);
tasks at 1 / 4 / 8 rows 1481 / 1474 / 1806, 2049 / 2395 / 2899, 1665 / 2139 / 2515. The stages in plan order (s is
the row count):

| Stage | In | Tasks | A task | Hands on |
|---|---|---|---|---|
| X | all | s | a row: the input RMSNorm, rounded to bf16, E4M3 per 128-group | shared `xq`, `sx`; a done flag |
| A | all | 246; 219 with the index | qkv_a on X's rows: a 16-row group over k < 4096 (164 tasks), or two groups (three with the index) over the other 2048 of k | fp32 sums: `qkv`, `qkv2` |
| AK | index | 8 | wk: a 16-row group on X's rows | fp32: `ik` |
| AW | index | 2s | 16 heads of a row's weights_proj on the normalized row rounded to bf16 (the norm computed again), VALU dots | `iw` |
| XB | all | s | a row: q_a as the sum of A's two ranges, its RMSNorm, bf16, E4M3 | `aq`, `sa` |
| B | all | 128 | q_b: a 16-row group | fp32: `q` |
| IB | index | 256 | wq_b: a 16-row group | fp32: `iq` |
| K | all | s | a row: the KV RMSNorm, RoPE of k_pe and of each head's q_pe, the KV row's write | the pool and `kvrow`; q_pe as bf16 in `query`; with the index a done flag |
| IK | index | s | a row's index key: LayerNorm, RoPE, Hadamard, power-of-two E4M3 | the index-K cache; a done flag |
| IQ | index | 8s | four heads of a row's index query, a head a wave, in E4M3, and their weights | `qf` |
| Q | all | 64 | q_nope · w_kc: 64 latent columns of a head for every row, on the bf16 MFMA | bf16: `query` |
| L | index | 256, 256, 255, 256, 255, 252, 252, 256 at 1–8 rows | a share of the pages of a row, or of up to four rows of one request: a page of 64 keys a wave, an E4M3 MFMA per 16 keys and 16 heads | tagged scores; a done flag |
| TG | index | 64s | a slice of a row's top-2048: a radix select by 6-bit digits, the row's slices exchanging histograms | `topk_indices`, and tagged copies in `tk` |
| S | all | 32 s g; g = 2 head groups up to 3 rows (7 with the index), else 1 | 64 top-k slots of a row: their KV rows into LDS as bf16; scores, softmax and P · V on the bf16 MFMA | a maximum, a sum of exps and a weighted latent (bf16) per head: `partials` |
| T | all | 16s | 128 of a head's 256 output columns for a row: the 32 parts merged, w_vc, bf16, E4M3 | `hq`, `hs` |
| O | all | 192 | o_proj: two 16-row groups; the ranks' sum and the stream | each rank's stream, in its peer buffer |
| M1 | MoE | 256, 64, 96, 128, 255, 252, 252, 256 at 1–8 rows | a share of a row: the post-attention RMSNorm, the logits of 1 to 8 experts, some of the row's 128-groups in E4M3 | `logits`; x in `xq8`, `xs8` (up to 4 rows) or shared `mq`, `ms` with a done flag |
| UG | MoE, 1–4 rows | 256 | every row's top 8; gate-up in tiles of 8 intermediates: the shared expert's 32 tiles on tasks 0–31, then on every task one tile of each of s routed experts | silu(gate) · up as bf16: `h` |
| DN | MoE, 1–4 rows | 256 | h in E4M3 once per 128-group; 24 of down's 6144 rows for every (row, slot); the 9 slots weighed and summed, the ranks' sum, plus the stream | `out` |
| M2 | MoE, 5–8 rows | 256 | every row's top 8, the rows' experts each once; gate-up units of a 16-row gate group with its up group | bf16: `h` |
| M3 | MoE, 5–8 rows | 256 | h in E4M3 into LDS; 24 of down's rows for each distinct expert; the slots weighed and summed, the ranks' sum, plus the stream | `out` |
| D1 | dense | 192 | gate-up: a 16-row group; the task normalizes and quantizes the stream's rows itself | fp32: `dgu` |
| D3 | dense | 192 | silu(gate) · up to bf16 and E4M3, per task; down: two 16-row groups; the ranks' sum, plus the stream | `out` |

**Hand-offs** (§ Code 2). (word, tag) pairs in uncached memory, stored whole at device scope (`sc1`), "so a reader
that sees the tag sees the value", polled at the same scope; "a reader on another XCD would otherwise hit its own
L2's stale lines" (`../hardware/gfx950/memory_and_sync.md` §2.4). The tag is the device-held step + 1, moved on by
the last workgroup, so the host does nothing per launch and it replays from a CUDA graph. A waiting task issues its
weight loads first; large shared results are followed by a tagged done flag.

**An fp8 linear is a set of GEMV tasks** (§ Code 4). A 128-K block of a 16-row group is one
`mfma_scale_f32_16x16x128_f8f6f4` at unit scales (weight as A, the rows' E4M3 input as B), scaled in fp32 by
weight block scale × row group scale; a task's four waves take a quarter of K each and add in wave order through
LDS. Weights load with `nt`, "each read once a launch, streamed past the caches". Head and entry use
`mfma_f32_16x16x32_bf16` on row-major bf16, without `nt`.

**Which operator boundaries are gone.** Inside a layer none is a launch; the launch boundaries left are between
calls. Inside one task, in registers and LDS: a norm's output before its quantization, the normalized latent and
RoPE values before the KV write, the attention's scores, the merged latent before quantization, gate and up before
SiLU, each slot's down output before the weighted sum; none of the four norms is a stage of its own (a norm alone
at this width read 1.006–1.024 against aiter's: [cases/rmsnorm_triton_hidden6144](rmsnorm_triton_hidden6144.md)).
Between tasks: fp32 (linear outputs the consumer rounds), E4M3 with group scales quantized once by the producer
(fp8 linears' inputs), bf16 (query, latents, activations, partial sums, the stream). qkv_a with its norms is the
split-K-plus-fold cut of [cases/mla_qkv_a_norm_gluon_hidden6144](mla_qkv_a_norm_gluon_hidden6144.md) moved into
the launch (K split at 4096 over two tasks; XB and K fold, § Code 5). The sparse attention of
[cases/dsa_sparse_mla_8_heads](dsa_sparse_mla_8_heads.md) merges by the last to arrive; here T polls the 32 parts
and applies w_vc and the quantization. The MoE has no sort and no route list (as
[cases/fused_moe_shuffled_16x16](fused_moe_shuffled_16x16.md) at 1–2 tokens): every workgroup of UG or M2
computes every row's top 8; to 4 rows each (row, slot) streams its expert (an expert chosen by several rows once
at 1, 2, 4 rows), from 5 rows the distinct experts are indexed in LDS by ballots. MoE with fp8 experts as its own
op at dim 7168: [cases/fp8_moe_gluon_dim7168](fp8_moe_gluon_dim7168.md).

**Between the GPUs** (§ Code 3). Each rank's uncached buffer per kind is exported by `hipIpcGetMemHandle`, the
handles exchanged through `torch.distributed`. Peer stores and own loads carry system scope (`sc0 sc1`); no fence,
no acquire; two halves by the tag's parity ([communication/ep_dispatch_combine](../communication/ep_dispatch_combine.md)
§2). The attention's sum is a reduce-scatter (O): task t's 32 columns belong to rank t mod 8, which adds the 8 bf16 partials in rank order and
stores bf16(`hidden_states` + sum) into each rank's stream region ("a quarter of an all-to-all's bytes"). The MLP's
sum is an all-to-all (DN, M3, D3): each rank stores its bf16 values into all 8 buffers and adds its 8 slots in rank
order. An owner-rank sum like this: [cases/mxfp4_latent_moe_gluon_dim7168](mxfp4_latent_moe_gluon_dim7168.md) (its
Mechanism, The tail); collectives in general: [communication/INDEX](../communication/INDEX.md).

**The three small ops**, 256 workgroups each: the head's 1210 16-row tiles in five rounds, bf16 sums gathered into
all 8 buffers; the entry's 48 tiles × 4 K parts folded at part 0 and broadcast; the embedding's rows summed over the
ranks. **Around the launch**: each row count is compiled on every rank before any runs it; a long wait prefetches
the kernel's next 64 KiB of code (`warm_code`).

**Taken from the call** (read; no port made): rows and top-k width (`topk_indices.shape[1]`, a multiple of 256)
as build constants, one binary per row count; the pool dtype and the ids' dtype as build flags; the page table's
width as a launch argument (asserted against the 2²¹-key score buffer); the TP size from
`torch.distributed.get_world_size()`; `eps`, `sm_scale`, the routed scaling factor. Pool, cache and expert weight
sizes are not read (raw 64-bit offsets, no bound). Everything else is written in `config.py` and file constants.

A port to another model's layer re-derives:
- **The dims.** K's row task holds a latent of 2 × 256 threads, a RoPE part of 64, 8 heads of 32 threads; XB one
  pass of 8 values a thread, a q rank of 2048; a hidden row three passes (model dim a multiple of 2048).
  `_unique_experts` asserts 256 routed experts; `DOWN_ROWS == 24` (model dim / 256); the attention's MFMA columns
  repeat 8 heads; UG's 256 tasks are 8 picks × 32 tiles of 8 intermediates (intermediate dim 256); `VOCAB` 154880;
  the entry needs model dim / TP in 16-row tiles, at most 64.
- **The plan.** Task counts, `s_groups`, `m1_tasks` and the cuts (`UG_ROWS` 4, `FRONT_K` 4096, `WINDOW` 8,
  `GROUP_KEYS` 2¹⁵) fit 256 workgroups and this model's timing: count again, then race.
- **The operators that differ.** Routing: `_route_start`, `_route_end`, `_top8_rounds`; activation: `_gu_out`,
  `_ug_emit`, `stage_d3`; rotary layout or KV row: `stage_k`; a full attention has no S as written.
- **The weight layout.** `gemv.py` reads 16 × 16 shuffled fp8 with 128 × 128 block scales; another layout changes
  `_weights` and `quant.py`. **Rows:** `MAX_ROWS` sizes scratch, peer buffers and LDS; an MFMA holds 16 rows.
- **The GPU and the group.** 256 CUs, and the residency every wait rests on; uncached allocation and IPC handles;
  head, entry and embedding need a TP size that is a multiple of 4.

## Code

### 1. The plan, and the walk every workgroup makes

`fused_layer.py`: `tasks` (line 309) holds each stage's task count; the walk, the kernel's body after its setup,
from line 2491 (`cta` is the workgroup). Not on fewer CUs than workgroups or beside another kernel
([gemm/correctness](../gemm/correctness.md) §4).

```python
        for k, (name, n, base) in enumerate(plan):
            t = (cta + (CTAS - base)) % CTAS
            # ...
            for r in range_constexpr(-(-n // CTAS)):
                if t + r * CTAS < n:
                    fns[name](c, t + r * CTAS)
                # the task's LDS free for the next
                fx.gpu.barrier()
        step_on(step, tag, tid, CTAS)
```

### 2. A hand-off: a (word, tag) pair, polled; the launch moves its own step on

`mailbox.py`: `poll1` (line 32), `step_on` (line 127, an agent-scope count-in, the last workgroup storing the tag).
A wait past `MAX_POLLS` (2²²) returns a stale word (§ Counter-signals).

```python
    while (v[1] != tag) & (polls < MAX_POLLS):
        rocdl.s_sleep(1)
        v = fx.Vector(bo.buffer_load(r, pair * 2, vec_width=2, dtype=T.i32, cache_modifier=cm))
        polls = polls + 1
    if polls >= MAX_POLLS:
        bo.buffer_store(fx.Int32(1), err, 0)
    return v[0]
```

### 3. The two sums over the ranks: a reduce-scatter with the stream, and an all-to-all

`fused_layer.py`: `_rank_sum4` (line 433) adds the 8 ranks' values in rank order; the end of `stage_o` (line 1332,
from line 1357); the MLP's sum is `_group_sum4`.

```python
        _group_put4_to(c, 0, n, acc, owner)
        if c["rank"] == owner:
            total, residuals = _o_sums(c, n)
            for p in range_constexpr(c["tp"]):
                # ...
                put2(c["peers"][p], c["sbase"] + n // 2, words[0], words[1], c["tag"], CM_SYS)
```

### 4. The fp8 GEMV: one E4M3 MFMA per 128-K block of a 16-row group

`gemv.py`: `_fp8_mfma` (line 35), `_weights` (line 49, loads with `NT`), the window of 8 units in flight (from
line 99).

```python
    a = fx.Vector.from_elements([fx.Vector(w)[e] for w in ws for e in range(4)], fx.Int32)
    b = fx.Vector.from_elements([fx.Vector(x)[e] for x in xs for e in range(4)], fx.Int32)
    zero, unit = fx.constant_vector(0.0, T.f32x4).ir_value(), fx.Int32(127)
    return rocdl.mfma_scale_f32_16x16x128_f8f6f4(T.f32x4, [a, b, zero, 0, 0, 0, unit, 0, unit])
```

### 5. A norm in the consumer's fold: q_a from qkv_a's two K ranges

`stage_xb` (`fused_layer.py` line 595): polls both ranges' sums, adds them, and `rmsnorm_quant_values` (`quant.py`)
normalizes, rounds to bf16 and quantizes at max(amax × fp32(1 / 448), the smallest normal fp32), the quotients by
an IEEE-rounded division.

```python
    got = poll2n([c["mb"]["qkv"]] * 4 + [c["mb"]["qkv2"]] * 4, at + at, c["tag"], c["err"])
    q_a = [_f32(a) + _f32(b) for main, rest in zip(got[:4], got[4:]) for a, b in zip(main, rest)]
```

## Result

Stored speedups over the baseline of § Applies when, per size in E1 *(field, E1)*: 1.915–3.483 for the three layer
forms at 48.7–133.0 µs, 2.207–3.265 for the NextN entry, 1.454–1.666 for the embedding, 1.431–1.521 for the head.
No size is under 1.05.

What a launch is worth: an empty kernel reads 1.69 µs replayed back to back in a CUDA graph, 3.93–4.29 µs on rulers
that profile the queue, and about 2.2 µs (one workgroup) on the kernel tracer since it signals only the timed kernels
([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md) E9;
[patterns/launch_floor_small_m](../patterns/launch_floor_small_m.md)); the stored values were timed before it did, the
ruler's settings not stored. One launch for each of the baseline's fifteen calls of a MoE layer is about 25 µs back to
back (estimated), a fifth of the 119 µs between the baseline's about 168 µs and the kernel's 48.7 µs at 1 row
(estimated from the stored speedup and time); calls that launch more than one kernel make it more (an fp8 linear is a
quantization and a GEMM). How the gap divides between launches, hand-offs and work was not timed; nor a stage alone, a
busy GPU, SGLang's path with registered buffers and without the extra norm, more than 8 rows, any port.

## Unverified records

From the package's comments and the op's definition, no ruler or run record:
- `head.py` without the nontemporal hint: "with it the weights stream at about 4.2 TB/s, without it about 5.8".
- `GROUP_KEYS`: four rows scored together from 0 keys on were 1.3 µs slower at 8K keys, 1.8 µs faster at 100K and
  4.5 at 200K, 8 rows 7.9 µs faster at 200K. `WINDOW`: 16 in flight with the input in LDS "measured slower" than 8.
- On MI355X, 8 ranks: SGLang's MoE layer with the index at 28.8 dB at the lowest of 24 sizes, the kernel 29.9 dB
  (41 dB where both select the same slots); SGLang's dense layer 41.3 dB; SGLang's top-k reaching 4.9% below the
  reference's 2048th score over 48 sizes, the kernel's 1.5%.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the nine kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] rows: speedup (µs), at a KV pool of 4096 slots unless a slot count is given. MoE layer, top-k given, fp8 pool: 1: 3.275 (49.3); 2: 3.409 (54.8); 3: 2.777 (63.7); 4: 2.637 (68.6); 5: 2.431 (81.7); 6: 2.304 (88.5); 7: 2.107 (96.6); 8: 2.043 (102.0). MoE layer, top-k given, bf16 pool: 1: 3.448 (48.7); 2: 3.483 (55.6); 3: 2.865 (63.9); 4: 2.766 (69.1); 5: 2.507 (81.6); 6: 2.351 (87.9); 7: 2.168 (97.3); 8: 2.089 (102.0). MoE layer with the index, fp8 pool: 1: 3.142 (67.4); 2: 3.216 (73.7); 3: 2.793 (82.4); 4: 2.589 (89.1); 5: 2.366 (106.0); 6: 2.264 (112.0); 7: 2.094 (122.0); 8: 2.095 (123.0); 1 at 100032 slots: 3.112 (71.1); 1 at 500032 slots: 2.867 (87.8); 4 at 100032 slots: 2.463 (97.5); 4 at 500032 slots: 2.07 (132.0). MoE layer with the index, bf16 pool: 1: 3.168 (68.9); 2: 3.239 (75.7); 3: 2.861 (84.0); 4: 2.679 (89.6); 5: 2.399 (107.0); 6: 2.298 (113.0); 7: 2.126 (124.0); 8: 2.129 (124.0); 1 at 100032 slots: 3.126 (71.9); 1 at 500032 slots: 2.94 (86.0); 4 at 100032 slots: 2.566 (96.0); 4 at 500032 slots: 2.105 (133.0). Dense layer with the index, fp8 pool: 1: 3.069 (62.3); 2: 3.111 (66.0); 3: 2.657 (71.6); 4: 2.434 (77.7); 5: 2.214 (86.2); 6: 2.119 (90.6); 7: 2.004 (96.8); 8: 1.915 (101.0); 1 at 100032 slots: 3.041 (64.1); 1 at 500032 slots: 2.817 (80.6); 4 at 100032 slots: 2.3 (85.5); 4 at 500032 slots: 1.926 (118.0). Dense layer with the index, bf16 pool: 1: 3.157 (63.1); 2: 3.169 (67.4); 3: 2.709 (72.2); 4: 2.519 (77.6); 5: 2.262 (87.5); 6: 2.174 (90.6); 7: 2.057 (96.5); 8: 1.958 (101.0); 1 at 100032 slots: 3.102 (65.3); 1 at 500032 slots: 2.876 (82.2); 4 at 100032 slots: 2.356 (86.7); 4 at 500032 slots: 1.969 (118.0). LM head: 1: 1.431 (52.3); 2: 1.521 (53.0); 3: 1.488 (54.8); 4: 1.491 (55.3); 5: 1.502 (55.6); 6: 1.503 (56.2); 7: 1.477 (58.0); 8: 1.468 (58.8). NextN entry: 1: 3.353 (18.0); 2: 3.097 (19.7); 3: 2.911 (21.1); 4: 2.736 (22.4); 5: 2.635 (23.5); 6: 2.537 (24.8); 7: 2.352 (26.2); 8: 2.257 (27.5). Embedding: 1: 1.503 (11.3); 2: 1.556 (11.2); 3: 1.568 (11.4); 4: 1.621 (11.5); 5: 1.633 (11.7); 6: 1.69 (11.8); 7: 1.62 (11.9); 8: 1.569 (12.1); the accuracy check stored with each of the 88 sizes reads passed (a GLM-5.3 decoder layer on one rank of 8, model dim 6144, with its head, NextN entry and embedding)
