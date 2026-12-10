---
title: "Communication between GPUs: EP against TP at a few tokens per GPU, and reading a collective in a trace"
kind: index
gens: [gfx950]
---

# Communication

The collectives of a multi-GPU step: the allreduce that joins TP's partial results, and the all-to-all dispatch
and combine that move tokens to their experts and back under EP. Two kinds of kernel move data between GPUs
inside the op: a fused EP MoE, whose FlyDSL kernels, taken from aiter's `MegaMoEV2`, dispatch, run both GEMMs
and combine in one launch per rank; and a TP layer doing its own all-reduces. The allreduce and standalone dispatch/combine kernels are aiter's (custom
allreduce, the FlyDSL EP dispatch/combine) and RCCL's. These pages are for choosing a parallel layout and for
reading a collective's time in a trace. Design pages for kernels that move data between GPUs, the fused EP MoE's
included, go here.

| Question | Read |
|---|---|
| EP or TP for a MoE layer at a few tokens per GPU (as in decode); what EP's dispatch pays for, and which changes moved it | `ep_dispatch_combine.md` |
| A trace gives the allreduce a large share of the step | `../pitfalls/nograph_trace_inflates_collectives.md` |
| Every TP rank computes the same projection whole: from which row count one rank's columns plus an all-gather is faster, by columns or by rows, and what aiter's all-gather costs | `replicated_projection_shard.md` |
| aiter's FlyDSL dispatch/combine and `MegaMoEV2` kernels: files, entry points, tuning tables | `../flydsl/kernels/flydsl_kernel_library.md` |
| The MoE GEMMs on either side of the dispatch | `../moe/INDEX.md` |
| A fused EP MoE as one call a GPU: quantization, fixed-slot dispatch, both GEMMs and the combine in one FlyDSL launch (8 GPUs, 48 experts each, hidden size 7168, top-6), its whole kernels and stored sizes; the persistent two-launch form at 1024–8192 tokens a GPU | `../cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8.md` |
| A kernel that does a TP layer's all-reduces itself: two reductions over mapped peer buffers with tagged hand-offs, an RMS norm and a sharded up projection in one launch a rank (a latent MoE's tail, 8 ranks) | `../cases/mxfp4_latent_moe_gluon_dim7168.md`, § Mechanism, The tail, and its `kernel_5/` |

## Elsewhere

- RCCL's environment variables (protocol, channels, algorithm):
  https://rocm.docs.amd.com/projects/rccl/en/latest/api-reference/env-variables.html
- aiter's custom allreduce: `csrc/include/custom_all_reduce.cuh` in ROCm/aiter.
