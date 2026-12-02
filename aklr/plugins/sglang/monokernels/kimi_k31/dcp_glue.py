# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's, not sgl-amd-mono's (VENDORED.md): SGLang's DCP reduce of the DSA layers' projected partials on the
one-launch reduce (``gfx950/stages/dcp_combine.py``).

SGLang's ROCm MLA forward projects every head's partial to the value width before the reduce (project before
merge) and calls ``dcp_a2a_lse_reduce`` on them: a pack, one NCCL all-to-all and the LSE combine, three
launches a DSA layer in every decode and verify step, routed by the monokernel or not. ``install`` (at the
spec's build, on every rank) puts ``reduce`` under the name that forward calls: it takes a [rows, heads, 128]
bf16 partial with its [rows, heads] f32 LSE over the ``a2a`` backend and hands every other call to SGLang's
function.

The launch's mailbox tag is the epoch, which the launch moves on itself (``common/epoch``: every CTA marks the
epoch it read and CTA 0 bumps it once all have), and the peer regions alternate with it: a rank that races
into the next layer's reduce writes the other half. ``SGLANG_AMD_MONO_K31_DCP_ADVANCE=0`` has ``reduce`` bump
it before each launch instead (a device op, which a captured graph replays): 7.9 against 6.5 us a reduce at 10
rows. The first reduce of a process outside a graph capture also runs SGLang's own and stops the server if the
two disagree: every rank makes that call, so the all-to-all it needs is whole.

``SGLANG_AMD_MONO_K31_DCP_COMBINE=0`` leaves SGLang's reduce in place; ``SGLANG_AMD_MONO_K31_DCP_ROWS`` is the
widest step served (384 rows; a wider one is SGLang's).
"""

import os

import torch

# The SGLang names this module reads.
SGLANG_READS = {
    "srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py": ("dcp_a2a_lse_reduce",),
    "srt/runtime_context.py": ("get_parallel",),
}

ENV = "SGLANG_AMD_MONO_K31_DCP_COMBINE"
ROWS_ENV = "SGLANG_AMD_MONO_K31_DCP_ROWS"
ADVANCE_ENV = "SGLANG_AMD_MONO_K31_DCP_ADVANCE"
# the worst head's relative L2 distance to SGLang's reduce at the first call: both round to bf16 once, from
# f32 sums in rank order
CHECK_REL = 0.01


def say(msg):
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"[k31 dcp] {msg}", flush=True)


def install(heads: int, deadline_s: float) -> bool:
    """Put the one-launch reduce under ``forward_mla_rocm.dcp_a2a_lse_reduce``; False where it does not apply
    (no DCP at this TP size, another comm backend, the switch off). Collective: every rank, in the same
    order."""
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla_rocm as forward
    from sglang.srt.runtime_context import get_parallel

    from aklr.plugins.sglang.monokernels.common import guard
    from aklr.plugins.sglang.monokernels.common.peer import PeerBuffer
    from aklr.plugins.sglang.monokernels.common.plan import BLOCKS
    from aklr.plugins.sglang.monokernels.kimi_k31.gfx950.stages import dcp_combine

    parallel = get_parallel()
    sglang_reduce = forward.dcp_a2a_lse_reduce
    if getattr(sglang_reduce, "_k31_dcp_combine", False):
        return True
    if os.environ.get(ENV, "1") != "1" or not parallel.dcp_enabled:
        return False
    if (
        parallel.dcp_comm_backend != "a2a"
        or parallel.dcp_group.world_size != dcp_combine.TP
        or heads % dcp_combine.TP
    ):
        say(
            f"SGLang's reduce kept: needs the a2a backend at DCP {dcp_combine.TP} "
            f"(here {parallel.dcp_comm_backend}, {parallel.dcp_group.world_size} ranks, {heads} heads)"
        )
        return False
    group = parallel.dcp_group
    rank = group.rank_in_group
    device = torch.device("cuda", torch.cuda.current_device())
    mmax = int(os.environ.get(ROWS_ENV, "384"))
    advance = os.environ.get(ADVANCE_ENV, "1") == "1"
    peers = PeerBuffer(dcp_combine.peer_bytes(mmax, heads), group.cpu_group, rank, dcp_combine.TP, device)
    peers.bytes.zero_()
    # the guard block, then a mark a CTA where the launch moves the epoch on itself
    epoch = torch.zeros(guard.GUARD_WORDS + (BLOCKS if advance else 0), dtype=torch.int32, device=device)
    ticks = guard.deadline_ticks(deadline_s)
    low = ticks & 0xFFFFFFFF
    epoch[guard.GUARD_DEADLINE] = low - (1 << 32) if low >= 1 << 31 else low
    epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
    step = epoch[:1]
    local = heads // dcp_combine.TP
    checked = []

    def serves(partials, lse, cp_group, comm_backend):
        return (
            comm_backend == "a2a"
            and cp_group is group
            and partials.dim() == 3
            and partials.shape[1] == heads
            and partials.shape[2] == dcp_combine.HEAD_DIM
            and 0 < partials.shape[0] <= mmax
            and partials.dtype == torch.bfloat16
            and partials.stride(2) == 1
            and lse.dtype == torch.float32
            and tuple(lse.shape) == tuple(partials.shape[:2])
        )

    def reduce(
        cp_attn_out, cp_attn_lse, cp_group, is_lse_base_on_e=True, cuda_graph_buffers=None, comm_backend="a2a"
    ):
        if not serves(cp_attn_out, cp_attn_lse, cp_group, comm_backend):
            return sglang_reduce(
                cp_attn_out,
                cp_attn_lse,
                cp_group,
                is_lse_base_on_e=is_lse_base_on_e,
                cuda_graph_buffers=cuda_graph_buffers,
                comm_backend=comm_backend,
            )
        rows = cp_attn_out.shape[0]
        out = cp_attn_out.new_empty((rows, local, dcp_combine.HEAD_DIM))
        if not advance:
            step.add_(1)
        dcp_combine.standalone(mmax, heads, 1, bool(is_lse_base_on_e), advance)(
            cp_attn_out.data_ptr(),
            cp_attn_lse.data_ptr(),
            out.data_ptr(),
            peers.addresses.data_ptr(),
            rank,
            epoch.data_ptr(),
            0,
            rows,
            cp_attn_out.stride(0) * 2,
            cp_attn_out.stride(1) * 2,
            cp_attn_lse.stride(0) * 4,
            cp_attn_lse.stride(1) * 4,
            stream=torch.cuda.current_stream(),
        )
        if not checked and not torch.cuda.is_current_stream_capturing():
            checked.append(True)
            theirs = sglang_reduce(
                cp_attn_out,
                cp_attn_lse,
                cp_group,
                is_lse_base_on_e=is_lse_base_on_e,
                cuda_graph_buffers=cuda_graph_buffers,
                comm_backend=comm_backend,
            ).float()
            mine = out.float()
            rel = ((mine - theirs).norm(dim=-1) / theirs.norm(dim=-1).clamp(min=1e-6)).max().item()
            say(f"first reduce: {rows} rows, worst head rel_l2 to SGLang's {rel:.2e}")
            if not rel < CHECK_REL:
                raise RuntimeError(
                    f"k31 dcp combine: rank {rank}'s first reduce is {rel:.2e} from SGLang's "
                    f"(bound {CHECK_REL}); {ENV}=0 keeps SGLang's"
                )
        return out

    reduce._k31_dcp_combine = True
    reduce._k31_keep = (peers, epoch)
    forward.dcp_a2a_lse_reduce = reduce
    size = peers.bytes.numel() >> 20
    say(
        f"the DSA layers' DCP reduce is one launch up to {mmax} rows ({heads} heads, peer buffer {size} MiB, "
        f"the epoch bumped by {'the launch' if advance else 'the host'})"
    )
    return True
