# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash's DSpark draft on gfx950: its spec and forward (RFC #43949).

A routed draft step (a block of rows a request, run as a TARGET_VERIFY batch) runs
``_Draft.forward``, which takes and returns what ``DeepseekV4ForCausalLMDSpark.forward``
does. Each stage is the target's layer launches (``spec._launch``: one launch where AKLR
serves it, else ``deepseek_v41_flash_attn_front`` and ``deepseek_v41_flash_attn_ffn``) on the draft's
route (128 experts, top-3, a FP4 group an ug task) and window (the 128-token window plus
the block's keys), each stage's MoE partials folded by the next stage where it runs as one
launch; the last stage's post settles in the head's combine (``deepseek_v41_flash_post_combine``). The stages'
seams follow the fused mHC boundary's arithmetic where SGLang's draft
runs the unfused one; the two agree within the kernels' bounds, so DSpark's acceptance
with and without the switch is the gate.
"""

from __future__ import annotations

import re

import torch

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Requirements,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Requirements,
    )

from aklr.plugins.sglang.monokernels.deepseek_v41_flash import spec as target

EXPERTS, TOPK = 128, 3  # the draft's route: the launch takes a FP4 group an ug task at 128 experts
WINDOW, SWA_WIDTH = 128, 192  # a row's window index slots: the window + the block
# the checkpoint's draft stages are mtp.{stage}
_CKPT_SHARED = re.compile(r"mtp\.(?P<i>\d+)\.ffn\.shared_experts\.(?P<w>w[123])\.(?P<kind>weight|scale)")

# by file under sglang/ (``f(p)``: a parameter, ``"x"``: a literal); test_contract.py pins them
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Requirements",
    ),
    "kernels/ops/layernorm/mhc.py": ("mhc_combine",),
    "srt/environ.py": ("envs", "SGLANG_DSPARK_EMBED_IN_GRAPH"),
    "srt/layers/logits_processor.py": (
        "LogitsProcessorOutput",
        "next_token_logits",
        "hidden_states",
    ),
    # DeepseekV4ForCausalLMDSpark.forward, which the routed forward stands in for
    "srt/models/deepseek_v4_dspark.py": (
        "forward(input_ids)",
        "forward(positions)",
        "forward(forward_batch)",
        "forward(input_embeds)",
        "stages",
        "forward_embed",
        "hc_mult",
        "hc_pre_from_prev_sublayer",
        "sample_from_anchor",
        '"dspark_n_routed_experts"',
        '"dspark_num_experts_per_tok"',
    ),
    "srt/models/deepseek_v4.py": (
        "wq_a",
        "wkv",
        "fuse_wqa_wkv",
        "q_head_norm",
        "n_local_heads",
        "compress_ratio",
    ),
    "srt/runtime_context.py": ("get_parallel", "get_spec", '"tp_group"'),
    "srt/speculative/dspark_components/dspark_config.py": ("dspark_gamma_from_num_draft_tokens",),
}


def _tokens_per_request(model) -> int:
    """A draft block's rows a request: gamma, or gamma + 1 without the anchor."""
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative.dspark_components.dspark_config import (
        dspark_gamma_from_num_draft_tokens,
    )

    gamma = dspark_gamma_from_num_draft_tokens(int(get_spec().speculative_num_draft_tokens))
    return gamma if model.sample_from_anchor else gamma + 1


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_parallel

    reasons, unseen = [], []
    route = (
        getattr(hf_config, "dspark_n_routed_experts", None),
        getattr(hf_config, "dspark_num_experts_per_tok", None),
    )
    if route != (EXPERTS, TOPK):
        reasons.append(f"draft route {route}: the kernels take {EXPERTS} experts, top-{TOPK}")
    rows = _tokens_per_request(model)
    if WINDOW + rows > SWA_WIDTH:
        reasons.append(f"a draft block of {rows} rows past {SWA_WIDTH} window slots")
    if not getattr(model, "hc_pre_from_prev_sublayer", False):
        reasons.append("needs V4.1's mHC hand-off between stages")
    if not envs.SGLANG_DSPARK_EMBED_IN_GRAPH.get():
        reasons.append("needs SGLANG_DSPARK_EMBED_IN_GRAPH: the forward embeds the block")
    heads = target.HF_CONFIG_HEADS // get_parallel().tp_size
    for i, stage in enumerate(model.stages):
        a, moe = stage.self_attn, stage.mlp
        if a.compress_ratio != 0 or a.q_head_norm or a.n_local_heads != heads:
            reasons.append(
                f"stage {i}: needs a window-only attention with {heads} local heads and no q head norm"
            )
        if moe.gate.weight.shape[0] != EXPERTS or not getattr(moe.experts.w13_weight, "is_shuffled", False):
            reasons.append(f"stage {i}: needs {EXPERTS} experts in aiter's shuffle")
        reasons += target.attn_layout_reasons(f"stage {i}", a)
        if any(
            ("shared expert fp8", i, p, k) not in copies for p in target._SHARED for k in ("weight", "scale")
        ):
            unseen.append(i)
    if target.shuffled_layout(s.self_attn for s in model.stages) is None:
        reasons.append("wqkv / wq_b / wo_b are aiter-preshuffled on some stages and row-major on others")
    if unseen:
        reasons.append(f"the shared expert's FP8 checkpoint tensors were not seen at load (stages {unseen})")
    return reasons


def _load_tensor(copies: dict, model, name: str, tensor: torch.Tensor) -> None:
    """Keep this rank's shard of each stage's FP8 shared expert, by its checkpoint
    name (``mtp.{stage}.ffn.shared_experts.{w1,w2,w3}.{weight,scale}``)."""
    from sglang.srt.runtime_context import get_parallel

    m = _CKPT_SHARED.fullmatch(name)
    if m is None or int(m["i"]) >= len(model.stages):
        return
    i, proj = int(m["i"]), target._CKPT_PROJ[m["w"]]
    p = get_parallel()
    dim = 1 if proj == "down_proj" else 0  # the TP-sharded intermediate dimension
    t = tensor.view(torch.uint8)
    n = t.shape[dim] // p.tp_size
    shard = t.narrow(dim, p.tp_rank * n, n).to(torch.cuda.current_device())
    copies["shared expert fp8", i, proj, m["kind"]] = shard.contiguous()


class _Draft:
    """One rank's draft monokernels: its launches, each stage's weights, the forward."""

    def __init__(self, lm, launches, stages: list):
        self.lm, self.launches, self.stages = lm, launches, stages

    def forward(self, plan, input_ids, positions, forward_batch, input_embeds=None, *_, **__):
        """``DeepseekV4ForCausalLMDSpark.forward`` for a routed draft step."""
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        lm = self.lm
        x = input_embeds
        if x is None:  # ``forward_embed``, from the target's whole table
            if lm.embed_tokens is None:
                raise ValueError(
                    "DeepseekV4ForCausalLMDSpark requires the target embed_tokens "
                    "(call attach_shared_modules first)."
                )
            x = target.embed(lm.embed_tokens, input_ids).unsqueeze(1)
            x = x.repeat(1, lm.hc_mult, 1)
        elif x.dim() == 2:  # SGLang 1.0.0's ``_forward_impl`` widens [T, hidden] embeds too
            x = x.unsqueeze(1).repeat(1, lm.hc_mult, 1)
        # a stage's post folds into the next stage's launch, the last stage's into the head's
        # combine (``target.post_combine``)
        pending, pre = (None, x, None, None), None
        self.launches.left = (False, False)
        M = x.shape[0]
        for j, L in enumerate(self.stages):
            # the next stage as one launch sums this stage's MoE partials itself
            red = j + 1 < len(self.stages) and self.launches.fused_served(self.stages[j + 1], M, True)
            out = target._launch(
                self.launches, L, plan, positions, forward_batch, pending, pre, hand={"out_partial": red}
            )
            # the owed post rides in the next stage's launch where it folds one, else SGLang's hc_post settles it
            last = j + 1 == len(self.stages)
            defer = last or red or self.launches.fold_ok(self.stages[j + 1], M, False)
            x, pre, pending = target._boundary_out(L.module, defer, *out)
            pending = pending or (None, x, None, None)
        _, x = target.post_combine(self.stages[-1].module, pending, pre, lm.hc_mult)
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)


def _build(model, hf_config, ctx) -> _Draft:
    from sglang.srt.runtime_context import get_parallel

    first = len(target.ROPE_TABLES)
    stages = [
        target._weights(ctx.copies, target.ROPE_TABLES, stage, i, TOPK)
        for i, stage in enumerate(model.stages)
    ]
    for n, (_, t) in enumerate(target.ROPE_TABLES[first:], first):
        ctx.copies["rope table", n] = t
    p = get_parallel()
    launches = target._Launches(
        model.stages[0].input_layernorm.weight.device,
        p.tp_size,
        p.tp_rank,
        bool(target.shuffled_layout(s.self_attn for s in model.stages)),
        draft=True,
        swa_width=SWA_WIDTH,
    )
    # K1 with and without an owed post; K2 on the window: no index source, no top-k; a stage as one launch
    layers = dict(enumerate(stages))
    launches.check_served(layers, list(ctx.widths), tok_par_of=lambda m: False, swa_width=SWA_WIDTH)
    launches.warm(layers, list(ctx.widths), tok_par_of=lambda m: False, swa_width=SWA_WIDTH)
    last = model.stages[-1]
    for rows in ctx.widths:
        target.warm_posts(last, last.norm.weight, model.hc_mult, rows=rows)
    install_markov_block(model)
    return _Draft(model, launches, stages)


SPEC = MonoSpec(
    name="deepseek_v41_dspark_draft_aklr",  # aklr
    devices={
        "gfx950": DeviceLimits(
            widths=target.SPEC_WIDTHS,
            tp_sizes=target.TP_SIZES,
            resident_blocks=target.RESIDENT_BLOCKS,
        )
    },
    # its target's PD gate (decode on MoRI) holds for the draft as well
    features=frozenset({Feature.SPECULATIVE_DECODING, Feature.PD_DISAGGREGATION}),
    # the launcher checks the target's; SGLang checks the draft runner's at its first routed step
    requires=Requirements(attention_backends=target.SPEC.requires.attention_backends),
    numerics=target.NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    load_tensor=_load_tensor,
    tokens_per_request=_tokens_per_request,
)


# ---------------------------------------------------------------- the sampled draft's Markov block
import functools
import logging

logger = logging.getLogger(__name__)

# by file under sglang/, as SGLANG_READS: what the Markov block's wiring reads
MARKOV_SGLANG_READS = {
    "srt/kernel_plugins/nvidia/binding.py": (
        "megakernel_draft_sampler",
        "built_megakernel",
        '"_megakernel"',
        # _InstalledMegakernel's fields and the built entries SGLang reads, which MarkovEntries stands in for
        "binding",
        "tensor_entry",
        "prepare",
        "widths",
        "graph_variants",
        "draft_loop",
        "draft_extend",
        "begin_draft_round",
    ),
    "srt/kernel_plugins/nvidia/dspark_binding.py": (
        "factory(gamma)",
        "factory(max_bs)",
        "factory(greedy_draft)",
        "factory(noise)",
        "factory(draft_tokens)",
        "factory(step_logits)",
        "factory(step_temperatures)",
        "step(model_hidden, anchor_tokens)",
    ),
    "srt/models/deepseek_v4_dspark.py": (
        "DSparkV4MarkovHead",
        "compute_base_logits",
        "_use_fp32_lm_head",
        "_opt_markov_w2_tp_shard",
        "sample_from_anchor",
        "markov_head",
        "markov_w1",
        "markov_w2",
        "_tp_shard",
        "_shard_group",
        "org_vocab_start",
        "org_vocab_end",
        "lm_head",
        "num_embeddings_per_partition",
    ),
    "srt/models/dspark.py": ("vocab_shard", "vocab_size"),
    "srt/speculative/dspark_components/dspark_draft.py": ("DraftNoise", "key", "offset"),
    "srt/speculative/dspark_components/dspark_draft_sampler.py": (
        "input_ids.view(bs, self.query_token_num)[:, 0]",
    ),
}

_MARKOV = "deepseek_v41_flash_markov_block"
# the op's sequences a call at most (its contract's n_seqs)
_MARKOV_MAX_SEQS = 64


class MarkovEntries:
    """What SGLang reads of a built draft through built_megakernel (``model.__dict__["_megakernel"]``): the draft
    sampler alone; no covered step, no graph variants, no EAGLE entries."""

    widths = ()
    draft_loop = draft_extend = begin_draft_round = graph_variants = None
    prepare = tensor_entry = binding = None

    def __init__(self, draft_sampler):
        self.draft_sampler = draft_sampler

    @property
    def built(self):
        return self

    def summary(self) -> str:
        return "the sampled DSpark draft's Markov block"


def install_markov_block(model) -> None:
    """Offer ``deepseek_v41_flash_markov_block`` to the DSpark draft ``model``'s sampler, through SGLang's draft
    sampler entry, unless something else holds the entry."""
    if "_megakernel" not in model.__dict__:
        model.__dict__["_megakernel"] = MarkovEntries(functools.partial(_markov_sampler, model))


def _markov_refusal(model, step_logits, greedy_draft: bool) -> str | None:
    """Why the op cannot take this draft's Markov block, else None: it takes a sampled block on bf16 base logits
    and weights, markov_w2 sharded with the vocabulary over torch.distributed's default group (its peer memory's),
    unpadded, and the sharded accept's f32 step logits."""
    import torch.distributed as dist

    if greedy_draft:
        return "a greedy draft"
    head = getattr(model, "markov_head", None)
    if type(head).__name__ != "DSparkV4MarkovHead":
        return f"a {type(head).__name__}"
    shard, group = getattr(head, "_tp_shard", None), getattr(head, "_shard_group", None)
    if shard is None or group is None or head.vocab_shard is None:
        return "markov_w2 is not TP-sharded"
    if getattr(model, "_use_fp32_lm_head", False) or not getattr(model, "_opt_markov_w2_tp_shard", False):
        return "base logits in f32 or gathered whole"
    if model.lm_head.weight.dtype != torch.bfloat16:
        return f"an lm_head of {model.lm_head.weight.dtype}"
    tp, rank = group.world_size, group.rank_in_group
    if not dist.is_initialized() or (dist.get_world_size(), dist.get_rank()) != (tp, rank):
        return "the shard group is not torch.distributed's default group"
    part = int(model.lm_head.num_embeddings_per_partition)
    start = rank * part
    if part * tp != head.vocab_size or (shard.org_vocab_start, shard.org_vocab_end) != (start, start + part):
        return "a padded vocabulary"
    if step_logits is None or step_logits.dtype != torch.float32 or step_logits.shape[-1] != part:
        return "no sharded accept"
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return f"markov weights of {w1.dtype} and {w2.dtype}"
    return None


def _block_ids(anchor, q: int):
    """The draft block's ids, [bs, q], column 0 ``anchor``: the block itself where ``anchor`` is its view, as
    SGLang's sampler takes it (``input_ids.view(bs, q)[:, 0]``), else the anchors copied into column 0."""
    bs = anchor.shape[0]
    end = (anchor.storage_offset() + bs * q) * anchor.element_size()
    if anchor.dtype == torch.int64 and anchor.stride(0) == q and end <= anchor.untyped_storage().nbytes():
        return anchor.as_strided((bs, q), (q, 1))
    ids = torch.zeros(bs, q, dtype=torch.int64, device=anchor.device)
    ids[:, 0] = anchor
    return ids


def _markov_sampler(
    model, *, gamma, max_bs, greedy_draft, noise, draft_tokens, step_logits, step_temperatures
):
    """SGLang's draft sampler factory: bs -> the op's step, or None where SGLang's Markov block runs. Every rank
    of the draft's group builds it together, before the draft's graphs are captured: the ranks agree on the batch
    sizes the op serves (``fallback_reason``), then each is called once on scratch buffers (where the kernels
    load and their peer memory is made)."""
    import torch.distributed as dist

    from aklr.plugins.sglang.monokernels.deepseek_v41_flash import spec as target

    why = _markov_refusal(model, step_logits, greedy_draft)
    head = getattr(model, "markov_head", None)
    group = getattr(head, "_shard_group", None)
    top = min(max_bs, _MARKOV_MAX_SEQS)
    served = [False] * top
    if why is None:
        api_fn = target.api_of(_MARKOV)
        shard = head._tp_shard
        q = gamma if model.sample_from_anchor else gamma + 1
        weights = {
            "markov_w1": head.markov_w1.weight,
            "markov_w2": head.markov_w2.weight[shard.org_vocab_start : shard.org_vocab_end],
            "tp_size": group.world_size,
            "noise_key": int(noise.key),
        }
        device, part = step_logits.device, step_logits.shape[-1]
        scratch = {
            "base_logits": torch.zeros(top, gamma, part, dtype=torch.bfloat16, device=device),
            "draft_block_ids": torch.zeros(top, q, dtype=torch.int64, device=device),
            "temperatures": torch.zeros(top, dtype=torch.float32, device=device),
            "noise_offset": torch.zeros(1, dtype=torch.int64, device=device),
            "tokens": torch.zeros(top, gamma, dtype=torch.int64, device=device),
            "step_logits": torch.zeros(top, gamma, part, dtype=torch.float32, device=device),
        }

        def scratch_call(bs):
            return weights | {k: v if k == "noise_offset" else v[:bs] for k, v in scratch.items()}

        served = [api_fn.fallback_reason(**scratch_call(bs)) is None for bs in range(1, top + 1)]
    if group is not None and dist.is_initialized():
        # every rank of the group alike: a rank whose op serves a size its peers' does not would wait for them
        agreed = torch.tensor(served, dtype=torch.int32)
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group.cpu_group)
        served = [bool(s) for s in agreed.tolist()]
    sizes = frozenset(bs for bs, ok in enumerate(served, 1) if ok)
    if not sizes:
        logger.info("DSpark draft: SGLang's Markov block runs (%s)", why or f"AKLR serves no {_MARKOV}")
        return lambda bs: None
    for bs in sorted(sizes):
        target._fell_back(_MARKOV, api_fn(**scratch_call(bs)))
    if group.rank_in_group == 0:
        logger.info(
            "DSpark draft: %s runs the sampled Markov block at batch sizes %s", _MARKOV, sorted(sizes)
        )

    def step(model_hidden, anchor_tokens):
        """SGLang's base logits, then the op's Markov block of a bs-sequence block: its tokens in
        ``draft_tokens``, its step logits in ``step_logits``, the noise counter advanced."""
        base_logits, features = model.compute_base_logits(model_hidden)
        bs = anchor_tokens.shape[0]
        tokens = draft_tokens[: bs * gamma].view(bs, gamma)
        call = weights | {
            "base_logits": base_logits.view(bs, gamma, -1),
            "draft_block_ids": _block_ids(anchor_tokens, q),
            "temperatures": step_temperatures[:bs],
            "noise_offset": noise.offset,
            "tokens": tokens,
            "step_logits": step_logits[:bs],
        }
        target._fell_back(_MARKOV, api_fn(**call), call)
        return tokens, features

    return lambda bs: step if bs in sizes else None
