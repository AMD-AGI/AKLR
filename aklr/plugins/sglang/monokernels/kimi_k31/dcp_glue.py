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
rows. At the first reduce of a process outside a graph capture the launch also runs on seeded partials and LSE
beside SGLang's own reduce of them, and the server stops if the two disagree: every rank makes that call, so the
all-to-all it needs is whole, and the call's own partials can be the zeros of a capture window's eager pass.

A Kimi-K3.1 layer multiplies the reduce's result by its output gate in the next launch (the wrapper of its
o_proj: ``kimi_k3_mla_output_gate`` on g_proj of the layer's input). ``install`` is given those layers and
notes, at each one's ``_dcp_project_partials`` (the argument of the reduce call), whose reduce comes next;
``reduce`` then has the layer compute its pending gate as the wrapper would, multiplies by it in the same
launch and leaves the wrapper none to apply. ``SGLANG_AMD_MONO_K31_DCP_GATE=0`` leaves the gate to SGLang's
launch.

The partials themselves are a bmm of the layer's latent partials with its value rows
(``_dcp_project_partials``, the reduce call's argument), a launch whose result is only put to the heads'
owners. The noted ``_dcp_project_partials`` hands the latents on unprojected where the reduce can take them
(``dcp_combine``'s ``project``: a dense bf16 [rows, heads, 512] and the layer's value rows, a copy with a
value's 512 contiguous made at its first call outside a capture) and the reduce's launch projects them;
where it cannot, the reduce runs the layer's own projection first. It does so from
``SGLANG_AMD_MONO_K31_DCP_PROJECT_ROWS`` rows on (36): below, the projection inside the launch delays the
puts by as long as the projection's own launch takes (11.8 against 7.4 + 4.7 us at 10 rows; 20.8 against
18.2 + 9.8 at 80). ``SGLANG_AMD_MONO_K31_DCP_PROJECT=0`` leaves the projection to SGLang's launch.

``SGLANG_AMD_MONO_K31_DCP_COMBINE=0`` leaves SGLang's reduce in place; ``SGLANG_AMD_MONO_K31_DCP_ROWS`` is the
widest step served (384 rows; a wider one is SGLang's).
"""

import os

import torch

# The SGLang names this module reads.
SGLANG_READS = {
    "srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py": (
        "dcp_a2a_lse_reduce",
        "_dcp_project_partials",
        "w_vc_qrep",
    ),
    "srt/models/kimi_k3.py": ("_gate_hidden_states", "_gate_pending_stream", "_compute_output_gate"),
    "srt/runtime_context.py": ("get_parallel",),
}

ENV = "SGLANG_AMD_MONO_K31_DCP_COMBINE"
ROWS_ENV = "SGLANG_AMD_MONO_K31_DCP_ROWS"
ADVANCE_ENV = "SGLANG_AMD_MONO_K31_DCP_ADVANCE"
GATE_ENV = "SGLANG_AMD_MONO_K31_DCP_GATE"
PROJECT_ENV = "SGLANG_AMD_MONO_K31_DCP_PROJECT"
PROJECT_ROWS_ENV = "SGLANG_AMD_MONO_K31_DCP_PROJECT_ROWS"
# the worst head's relative L2 distance to SGLang's reduce at the first call: both round to bf16 once, from
# f32 sums in rank order
CHECK_REL = 0.01
# the seed of the first reduce's check inputs, plus the rank
CHECK_SEED = 3101


def say(msg):
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"[k31 dcp] {msg}", flush=True)


def _note(attn, pending, takes_latents) -> None:
    """Have ``attn``'s ``_dcp_project_partials`` leave the layer in ``pending`` before it projects: SGLang calls
    it as the argument of the layer's reduce. Where ``takes_latents`` says the reduce's launch can project
    them, the latents go on as they are, with the layer's own projection for a reduce that cannot after all."""
    project = attn._dcp_project_partials

    def noted(attn_output):
        pending[0] = attn
        pending[1] = None
        wv = takes_latents(attn, attn_output)
        if wv is None:
            return project(attn_output)
        pending[1] = (attn_output, wv, project)
        return attn_output

    attn._dcp_project_partials = noted


def _pending_gate(attn, rows: int, width: int):
    """The output gate ``attn``'s o_proj wrapper is about to apply to a [rows, width] bf16 reduce, computed as
    the wrapper computes it and taken from the wrapper; None where there is none pending, or it is not a dense
    bf16 g_proj of ``rows`` inputs on this stream."""
    hidden = getattr(attn, "_gate_hidden_states", None)
    if (
        hidden is None
        or not getattr(attn, "use_output_gate", False)
        or attn._gate_pending_stream is not None
        or hidden.shape[0] != rows
        or attn.g_proj.weight.shape[0] != width
        or attn.g_proj.weight.dtype != torch.bfloat16
        or attn.o_proj.weight.dtype != torch.bfloat16
    ):
        return None
    gate = attn._compute_output_gate(hidden)
    if tuple(gate.shape) != (rows, width) or gate.dtype != torch.bfloat16 or not gate.is_contiguous():
        raise RuntimeError(
            f"k31 dcp combine: the output gate is {tuple(gate.shape)} {gate.dtype}, not a dense "
            f"({rows}, {width}) bf16; {GATE_ENV}=0 leaves it to SGLang"
        )
    attn._gate_hidden_states = None
    return gate


def install(heads: int, deadline_s: float, layers=()) -> bool:
    """Put the one-launch reduce under ``forward_mla_rocm.dcp_a2a_lse_reduce``; False where it does not apply
    (no DCP at this TP size, another comm backend, the switch off). ``layers``: the attention modules whose
    output gate the reduce may take. Collective: every rank, in the same order."""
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
    # the layer whose _dcp_project_partials ran last (its reduce is the next call), and the latents it handed
    # on unprojected with their value rows and the layer's own projection
    pending = [None, None]
    gate_on = os.environ.get(GATE_ENV, "1") == "1"
    project_on = os.environ.get(PROJECT_ENV, "1") == "1"
    project_rows = int(os.environ.get(PROJECT_ROWS_ENV, "36"))
    value_rows = {}  # layer -> (its replica, the replica with a value's latent contiguous)

    def takes_latents(attn, latents):
        """The value rows the launch multiplies ``latents`` by, None where it does not project them."""
        replica = getattr(attn, "w_vc_qrep", None)
        if (
            not project_on
            or replica is None
            or latents.dim() != 3
            or tuple(latents.shape[1:]) != (heads, dcp_combine.LATENT)
            or not project_rows <= latents.shape[0] <= mmax
            or latents.dtype != torch.bfloat16
            or latents.stride(2) != 1
            or replica.dtype != torch.bfloat16
            or tuple(replica.shape) != (heads, dcp_combine.LATENT, dcp_combine.HEAD_DIM)
        ):
            return None
        kept = value_rows.get(attn)
        if kept is None or kept[0] is not replica:
            if torch.cuda.is_current_stream_capturing():
                return None
            kept = value_rows[attn] = (replica, replica.transpose(1, 2).contiguous())
            torch.cuda.current_stream(replica.device).synchronize()
        return kept[1]

    if gate_on or project_on:
        for attn in layers:
            _note(attn, pending, takes_latents)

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
        attn, pending[0] = pending[0], None
        held, pending[1] = pending[1], None
        wv = None
        if held is not None and held[0] is cp_attn_out:
            # latents, handed on unprojected: the launch's to project, else the layer's own projection first
            if (
                comm_backend == "a2a"
                and cp_group is group
                and cp_attn_lse.dtype == torch.float32
                and tuple(cp_attn_lse.shape) == tuple(cp_attn_out.shape[:2])
            ):
                wv = held[1]
            else:
                cp_attn_out = held[2](cp_attn_out)
        if wv is None and not serves(cp_attn_out, cp_attn_lse, cp_group, comm_backend):
            return sglang_reduce(
                cp_attn_out,
                cp_attn_lse,
                cp_group,
                is_lse_base_on_e=is_lse_base_on_e,
                cuda_graph_buffers=cuda_graph_buffers,
                comm_backend=comm_backend,
            )
        rows = cp_attn_out.shape[0]
        gate = None if attn is None or not gate_on else _pending_gate(attn, rows, local * dcp_combine.HEAD_DIM)

        def launch(partials, lse):
            """The one-launch reduce of ``partials`` and ``lse`` (this rank's), with this call's gate and value rows."""
            dst = partials.new_empty((rows, local, dcp_combine.HEAD_DIM))
            if not advance:
                step.add_(1)
            dcp_combine.standalone(
                mmax, heads, 1, bool(is_lse_base_on_e), advance, gate is not None, wv is not None
            )(
                partials.data_ptr(),
                lse.data_ptr(),
                dst.data_ptr(),
                peers.addresses.data_ptr(),
                rank,
                epoch.data_ptr(),
                0,
                rows,
                partials.stride(0) * 2,
                partials.stride(1) * 2,
                lse.stride(0) * 4,
                lse.stride(1) * 4,
                0 if gate is None else gate.data_ptr(),
                0 if wv is None else wv.data_ptr(),
                stream=torch.cuda.current_stream(),
            )
            return dst

        out = launch(cp_attn_out, cp_attn_lse)
        if not checked and not torch.cuda.is_current_stream_capturing():
            # The first eager call can be the eager pass of a graph capture's window, where SGLang's group
            # collectives may hand back zeros without reducing, so the call's own partials can be zeros: the check
            # runs on seeded partials and LSE of the call's shapes, each rank's its own, through the same launch and
            # through SGLang's reduce (its a2a reduces on any pass).
            checked.append(True)
            gen = torch.Generator(device=cp_attn_out.device).manual_seed(CHECK_SEED + rank)
            partials = torch.randn(
                cp_attn_out.shape, generator=gen, device=cp_attn_out.device, dtype=torch.float32
            ).to(cp_attn_out.dtype)
            lse = 4 * torch.randn(cp_attn_lse.shape, generator=gen, device=cp_attn_lse.device, dtype=torch.float32)
            mine = launch(partials, lse)
            theirs = sglang_reduce(
                partials if wv is None else held[2](partials),
                lse,
                cp_group,
                is_lse_base_on_e=is_lse_base_on_e,
                cuda_graph_buffers=cuda_graph_buffers,
                comm_backend=comm_backend,
            )
            if gate is not None:
                # the wrapper's own fallback: both factors bf16, the product rounded once
                theirs = theirs * torch.sigmoid(gate).view_as(theirs)
            theirs, mine = theirs.float(), mine.float()
            rel = ((mine - theirs).norm(dim=-1) / theirs.norm(dim=-1).clamp(min=1e-6)).max().item()
            say(
                f"first reduce: {rows} rows{', the value projection in the launch' if wv is not None else ''}"
                f"{', the output gate in the launch' if gate is not None else ''}, on seeded partials and LSE: "
                f"worst head rel_l2 to SGLang's {rel:.2e} (SGLang's out's norm {theirs.norm().item():.4g})"
            )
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
    gated = len(layers) if gate_on else 0
    projected = len(layers) if project_on else 0
    say(
        f"the DSA layers' DCP reduce is one launch up to {mmax} rows ({heads} heads, peer buffer {size} MiB, "
        f"the epoch bumped by {'the launch' if advance else 'the host'}"
        f"{f', the value projection of {projected} layers in it from {project_rows} rows' if projected else ''}"
        f"{f', the output gate of {gated} layers in it' if gated else ''})"
    )
    return True
