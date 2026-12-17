# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's attention on a token-sharded step of vLLM 0.35.0, with every rank's projection weights on each rank.

What vLLM runs. From vLLM 0.35.0 an eager step of ``VLLM_ROCM_MUSE_SP_MIN_TOKENS`` rows or more under TP with expert
parallelism (a prompt chunk) keeps the residual stream by rows across the ranks (``TokenShard``): a rank holds one
W-th of the rows. A rank's QKV and ``o_proj`` weights are its own heads', so a layer's attention all-gathers the
rows before its QKV projection (every rank's heads read every row: [n, 8192] into each rank) and reduce-scatters the
ranks' partials of ``o_proj`` after it ([n, 8192] again).

What runs here, for a step of SHARD_ATTENTION_ROWS' rows or more. Each rank holds every rank's QKV, O-gate and
``o_proj`` weights. A rank projects its own rows for every rank's heads, QKV and O-gate in one GEMM as vLLM's fused
projection is (a GEMM of an eager step costs the host about 0.1 ms to launch, and the host is what bounds these
steps); one all-to-all hands every rank all the rows of its own heads' Q, K and V (the TP layout, so vLLM's QK-norm,
RoPE, KV-cache insert and attention run as they are); a second all-to-all returns the attention's output of every
rank's heads on the rank's rows, which the rank gates and multiplies by the whole ``o_proj``. The ranks exchange
[n, 1280] and [n, 1024] where vLLM's step moves [n, 8192] twice, and the sum over the ranks is inside one GEMM.

This is the layout of vLLM's own Ulysses attention (``MuseSparkAttention.forward_ulysses``, off by default:
``additional_config={"ulysses_prefill": "full"}``), and the two all-to-alls are vLLM's
(``ulysses_sp.a2a_tokens_to_heads`` and ``a2a_heads_to_tokens``). vLLM's Ulysses makes the weights, the rows and the
exchanged payloads FP8. Here they stay bf16 and each product is the projection's own GEMM (vLLM's linear method) on
the gathered weight, so a step computes what vLLM's token-sharded step computes: the same products, the ranks' sum
of ``o_proj`` rounded once where the reduce-scatter rounds it at every hop. A model that runs vLLM's Ulysses, or its
monokernel, is left to them.

The weights are all-gathered in the model's post-load hook (``MuseSparkForCausalLM.process_weights_after_loading``,
where vLLM builds its Ulysses copies: before it sizes the KV cache), the size of the model's attention weights over
all the ranks (Muse Spark under TP8: 436 MB a layer, 25 GiB a rank over the 62 layers), and only where on every rank
they are at most a third of what vLLM's memory budget leaves for the KV cache. Every load and update path of vLLM
0.35.0 ends in that hook (``finalize_model_weights``): a later call refills the held weights in place, as vLLM
refills its Ulysses copies. From the start of a reload, a weight transfer or a reset until that refill the held
weights are set aside (``weights_changing``) and the steps are vLLM's. A step reads them only while the layer's own
weights are still the tensors and the memory they were gathered from.

This is a route with no op behind it: it changes which rank multiplies which rows and what the ranks exchange, not
what is computed, so it has no contract and no ``aklr validate``. It is checked against vLLM's own functions where
the weights are gathered, at SHARD_ATTENTION_ROWS' rows, at a row count the ranks do not divide and at the quarters
up to the most rows a step can have: on rows of the check's own, each layer's QKV of all the rows for the rank's
heads against QKV of the rank's rows for every rank's heads and the all-to-all, and the ranks' sum of the ``o_proj``
partials of the gated heads (in float32: vLLM's reduce-scatter goes through RCCL, whose bf16 sum is itself a few
percent of a row's rms from it) against the all-to-all of the heads, the gate and the whole ``o_proj`` on the rank's
rows. The ranks exchange their verdicts and the weights are kept only where every rank's agreed. The wide GEMMs are
shapes vLLM does not call, whose kernel aiter's tuned table picks by the rows a rank multiplies; the check runs
them at those row counts and not at the ones between. Both sides of the check are vLLM's linear method, so it shows
a wide GEMM that differs from the narrow one, not a defect the two share.
``AKLR_DISABLE=muse_spark_shard_attention@1.0`` turns the route off (it has no contract: the id names it for that
alone).

A rank that took this path while another did not would wait in a collective, so every decision reads only what the
ranks have alike (the step's rows, the model's configuration) or was agreed by all of them (the memory, the
check)."""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import ranks

__all__ = ["ROUTE_ID", "SHARD_ATTENTION_ROWS", "attention", "hold", "weights_changing"]
_LOGGER = logging.getLogger(__name__)
# what AKLR_DISABLE names the route by
ROUTE_ID = "muse_spark_shard_attention@1.0"
# the fewest rows of a token-sharded step whose attention runs with the held weights, by the model's hidden size
# (Muse Spark's: 8192). Below, a rank multiplies too few rows for the eight times wider weights it reads. A model
# without an entry holds no weights
SHARD_ATTENTION_ROWS = {8192: 4096}
# the held weights are at most 1 / _WEIGHTS_SHARE of what vLLM's memory budget leaves for the KV cache
_WEIGHTS_SHARE = 3
# the check's row counts past the first: this many equal steps up to the most rows of a step
_CHECK_STEPS = 4
# and the first plus this, which the ranks do not divide (the last rank's rows end in padding)
_CHECK_ODD_ROWS = 13
# rows compared at a time, in float64
_CHECK_BLOCK = 1024
_MODEL = "vllm.models.muse_spark.amd.model"
_ULYSSES = "vllm.models.muse_spark.amd.ulysses_sp"
_QKV_PROJ, _O_PROJ = "MuseSparkQKVOGateParallelLinear", "RowParallelLinear"
_LINEAR_METHOD = "UnquantizedLinearMethod"
# set on a MuseSparkAttention: its _Held
_HELD = "_aklr_shard_attention"
# set on a MuseSparkModel at its first post-load hook: the fewest and the most rows of a step whose attention runs
# with the weights its layers hold, () where they hold none
_HOLDS = "_aklr_shard_attention_rows"


class _Held:
    """One attention layer's projection weights of every rank, the ranks' heads one after the other: ``qkvg``
    [W * (q + 2 kv) + W * q, hidden], every rank's QKV rows and then every rank's O-gate rows (the rows of the
    fused QKV + O-gate projection, one matrix for one GEMM), ``o`` [hidden, W * q]; ``sources``, the layer's own
    weights they were gathered from (projection, weight, memory); ``first``, the fewest rows of a step that
    runs with them; and ``stale``, set while vLLM writes new weights into the layer's own (``weights_changing``)."""

    __slots__ = ("first", "o", "qkvg", "sources", "stale", "world")

    def __init__(self, qkvg: torch.Tensor, o: torch.Tensor, sources: tuple, world: int, first: int) -> None:
        self.qkvg, self.o = qkvg, o
        self.sources = sources
        self.world = world
        self.first = first
        self.stale = False

    @property
    def nbytes(self) -> int:
        return self.qkvg.nbytes + self.o.nbytes


def attention(attn, positions, hidden_states, shard):
    """``MuseSparkAttention.forward`` of a token-sharded step from the rank's rows of its input to the rank's rows
    of its output, with every rank's weights (``forward_ulysses`` in bf16), or why the step is vLLM's."""
    held = attn.__dict__.get(_HELD)
    if held is None:
        return FallbackReason.OUT_OF_CONTRACT
    vllm = sys.modules[_MODEL]
    if type(shard) is not vllm.TokenShard or shard.world != held.world:
        # vLLM's own Ulysses step, or a shard of another split than the weights were gathered for
        return FallbackReason.OUT_OF_CONTRACT
    if shard.num_tokens < held.first:
        return FallbackReason.NO_WORKLOAD
    if held.stale or not _current(attn, held):
        return FallbackReason.OUT_OF_CONTRACT
    usp = sys.modules[_ULYSSES]
    split = attn.q_size + 2 * attn.kv_size
    # [rows, W * (q + 2 kv) + W * q]: the rank's rows through every rank's QKV rows, then every rank's O-gate rows
    projected = _projected(attn.qkv_proj, held.qkvg, hidden_states)
    # the QKV columns by owning rank -> [n, q + 2 kv]: every row's Q, K and V of this rank's heads
    qkv = usp.a2a_tokens_to_heads(projected[:, : held.world * split], split, shard)
    q, k, v, _ = attn._qk_norm_rope_kv_insert(qkv, positions)
    # as MuseSparkAttention.forward: k and v withheld where the fused kernel has written the KV cache
    if attn.fused_qk_norm_rope_kv_insert:
        attn_output = attn.attn(q, None, None)
    else:
        attn_output = attn.attn(q, k, v)
    # [n, q] -> [rows, W * q]: every rank's heads' output on this rank's rows
    heads = usp.a2a_heads_to_tokens(attn_output.reshape(-1, attn.q_size), shard)
    # the O-gate columns are rows of the wider product, as the gate vLLM's own attention hands its gated O-norm
    return _projected(attn.o_proj, held.o, _gated(vllm, attn, heads, projected[:, held.world * split :]))


def hold(model) -> None:
    """Called behind Muse Spark's post-load hook with its text model (``MuseSparkModel``), on every rank at the same
    point of a load or a weight update. The first call, before vLLM sizes the KV cache, decides whether the model's
    attention layers hold every rank's weights, gathers and checks them; a later one (a reload, a weight transfer)
    refills what is held and checks it again. A model whose first call held nothing holds nothing later: the
    memory is the KV cache's by then."""
    rows = model.__dict__.get(_HOLDS)
    if rows is None:
        setattr(model, _HOLDS, _first(model))
    elif rows:
        setattr(model, _HOLDS, _refilled(model, *rows))


def weights_changing(model) -> None:
    """vLLM starts writing new weights into ``model`` (the model its worker runs, which holds Muse Spark's text
    model) in place: a reload, a weight transfer, a reset. The layers' own weights stay the tensors and the memory
    the held ones were gathered from, so nothing a step reads shows it: the held weights are set aside here, and a
    token-sharded step is vLLM's until the post-load hook at the update's end refills them (``hold``). An update
    that fails before that hook leaves them aside. vLLM makes the call this stands behind on every worker between
    the same two steps, so every rank sets them aside alike."""
    for module in model.modules():
        held = getattr(module, _HELD, None)
        if held is not None:
            held.stale = True


def _first(model) -> tuple:
    """Gather and check the weights of ``model``'s attention layers; the fewest and the most rows of a step that
    runs with them where they are held on every rank, else ()."""
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    if tp.world_size == 1 or ROUTE_ID in env.disabled_contracts():
        return ()
    attns, why = _attentions(model, tp)
    first, last = 0, 0
    if attns:
        hidden = attns[0].qkv_proj.weight.shape[1]
        first, last = SHARD_ATTENTION_ROWS.get(hidden, 0), _most_rows()
        if not first:
            why = f"no row count is set for a hidden size of {hidden}"
        elif last < first:
            why = f"a step has at most {last} rows"
    if not why:
        needed = tp.world_size * sum(a.qkv_proj.weight.nbytes + a.o_proj.weight.nbytes for a in attns)
        budget = _kv_budget(attns[0].qkv_proj.weight.device)
        if needed * _WEIGHTS_SHARE > budget:
            why = (
                f"{needed / 2**30:.1f} GiB of the {budget / 2**30:.1f} GiB vLLM's memory budget leaves for the "
                "KV cache"
            )
    if not ranks.all_ranks(not why, tp.cpu_group):
        _LOGGER.warning(
            "aklr Muse Spark: the other ranks' attention weights are not taken (here: %s); the token-sharded "
            "attention keeps its all-gather and reduce-scatter",
            why or "they could be, on another rank not",
        )
        return ()
    for attn in attns:
        setattr(attn, _HELD, _Held(*_gathered(attn, tp), _sources(attn), tp.world_size, first))
    held = _verified(attns, tp, first, last)
    # the gathers' and the check's blocks back to the device before vLLM measures what the KV cache can take
    torch.cuda.empty_cache()
    return (first, last) if held else ()


def _refilled(model, first: int, last: int) -> tuple:
    """The held weights again from the model's own after a reload or a weight update, in place, and checked again;
    dropped on every rank where a layer is no longer what its weights were gathered for."""
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    attns, _ = _attentions(model, tp)
    fits = bool(attns) and all(_fits(attn, tp) for attn in attns)
    if not ranks.all_ranks(fits, tp.cpu_group):
        _drop(model, "the model's attention layers are not the ones the weights were gathered for")
        return ()
    for attn in attns:
        held = attn.__dict__[_HELD]
        for kept, new in zip((held.qkvg, held.o), _gathered(attn, tp), strict=True):
            kept.copy_(new)
        held.sources = _sources(attn)
        held.stale = False
    held = _verified(attns, tp, first, last)
    # the gathers' and the check's blocks back to the device, as after the first gather
    torch.cuda.empty_cache()
    return (first, last) if held else ()


def _fits(attn, tp) -> bool:
    """Whether the weights ``attn`` holds have the shapes its own weights gather to."""
    held = attn.__dict__.get(_HELD)
    qkv, o = attn.qkv_proj.weight, attn.o_proj.weight
    return (
        held is not None
        and held.world == tp.world_size
        and held.qkvg.shape == (tp.world_size * qkv.shape[0], qkv.shape[1])
        and held.o.shape == (o.shape[0], tp.world_size * o.shape[1])
    )


def _attentions(model, tp) -> tuple[list, str]:
    """The attention layers of ``model`` where it is Muse Spark's text model with a token-sharded stream that
    neither vLLM's Ulysses nor its monokernel takes, and every layer's attention is the gated one with plain
    projections of this TP group; else none, and why."""
    vllm = sys.modules.get(_MODEL)
    if vllm is None or _ULYSSES not in sys.modules or type(model) is not vllm.MuseSparkModel:
        return [], "the model is not vLLM's MuseSparkModel"
    if not model.token_shard_min_tokens:
        return [], "the model's steps are not token-sharded"
    if getattr(model, "ulysses_prefill", False):
        return [], "vLLM's Ulysses prefill is on"
    if getattr(model, "mono", None) is not None:
        return [], "vLLM's monokernel is attached"
    attns = [layer.self_attn for layer in model.layers[model.start_layer : model.end_layer]]
    for idx, attn in enumerate(attns):
        qkv, o = attn.qkv_proj, attn.o_proj
        if not (
            type(attn) is vllm.MuseSparkAttention
            and attn.fuse_o_norm_gate
            and attn.q_size == attn.num_heads * attn.head_dim
            and _plain(qkv, _QKV_PROJ)
            and _plain(o, _O_PROJ)
            and qkv.tp_size == o.tp_size == tp.world_size
            # the fused projection's rows: [q | k | v | o-gate]
            and qkv.weight.shape[0] == 2 * attn.q_size + 2 * attn.kv_size
            and o.weight.shape == (qkv.weight.shape[1], attn.q_size)
            # each rank's partial, which the step reduce-scatters
            and o.input_is_parallel
            and not o.reduce_results
        ):
            return [], f"layer {idx}'s attention is not the gated one with plain projections of this TP group"
    if not attns:
        return [], "the model has no attention layers"
    return attns, ""


def _plain(proj, name: str) -> bool:
    """Whether ``proj`` is vLLM's linear layer of the class ``name`` with a plain bf16 weight its GEMM takes whole:
    no LoRA wrapper (its ``weight`` is the base layer's, and the gathered one would drop the adapter), vLLM's
    unquantized linear method (a quantized one's weight is not the matrix), no bias."""
    weight = getattr(proj, "weight", None)
    return (
        type(proj).__name__ == name
        and not hasattr(proj, "base_layer")
        and type(getattr(proj, "quant_method", None)).__name__ == _LINEAR_METHOD
        and getattr(proj, "bias", None) is None
        and isinstance(weight, torch.Tensor)
        and weight.dim() == 2
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
    )


def _most_rows() -> int:
    """The most rows a step can have (``max_num_batched_tokens``), 0 where no vLLM config is current."""
    from vllm.config import get_current_vllm_config_or_none

    scheduler = getattr(get_current_vllm_config_or_none(), "scheduler_config", None)
    return int(getattr(scheduler, "max_num_batched_tokens", 0) or 0)


def _kv_budget(device) -> int:
    """What vLLM's memory budget leaves for the KV cache on this rank at the model's post-load hook:
    ``gpu_memory_utilization`` of the device's memory less what is in use on it, or, where the server fixes the KV
    cache's size (``--kv-cache-memory-bytes``, which sets that budget aside), the free memory less that size. vLLM
    sizes the KV cache after its profile run from the same budget, so the held weights come out of it one for one.
    A draft model is loaded after this hook: what it takes is still counted as the KV cache's here."""
    from vllm.config import get_current_vllm_config_or_none

    cache = getattr(get_current_vllm_config_or_none(), "cache_config", None)
    free, total = torch.cuda.mem_get_info(device)
    fixed = getattr(cache, "kv_cache_memory_bytes", None)
    if fixed:
        return free - fixed
    utilization = getattr(cache, "resolved_gpu_memory_utilization", None)
    if utilization is None:
        utilization = getattr(cache, "gpu_memory_utilization", None)
    if utilization is None:
        return free
    return int(utilization * total) - (total - free)


def _gathered(attn, tp) -> tuple[torch.Tensor, torch.Tensor]:
    """Every rank's QKV rows and then every rank's O-gate rows of ``attn`` in one matrix, and every rank's
    ``o_proj`` columns; the ranks one after the other."""
    world, split = tp.world_size, attn.q_size + 2 * attn.kv_size
    # [W, q + 2 kv + q, hidden]: each rank's rows of the fused projection
    fused = tp.all_gather(attn.qkv_proj.weight.detach(), 0).view(
        world, 2 * attn.q_size + 2 * attn.kv_size, -1
    )
    hidden = fused.shape[-1]
    qkvg = torch.cat([fused[:, :split].reshape(world * split, hidden), fused[:, split:].reshape(-1, hidden)])
    return qkvg, tp.all_gather(attn.o_proj.weight.detach(), 1).contiguous()


def _sources(attn) -> tuple:
    return tuple((proj, proj.weight, proj.weight.data_ptr()) for proj in (attn.qkv_proj, attn.o_proj))


def _current(attn, held: _Held) -> bool:
    """Whether the held weights are still of the layer's own as far as those show: each projection is the
    layer the weights were gathered from (vLLM installs its LoRA wrappers after the load, so after the
    post-load hook: a wrapper shows its base layer's weight, and the held weights would drop its adapter), and
    each weight is the tensor and the memory it was gathered from. vLLM's loaders write new weights into
    that memory in place, which this does not show: those end in the post-load hook, which refills
    (``hold``). The first step that finds one replaced drops the layer's held weights for good."""
    if all(
        own is proj and proj.weight is weight and weight.data_ptr() == memory
        for own, (proj, weight, memory) in zip((attn.qkv_proj, attn.o_proj), held.sources, strict=True)
    ):
        return True
    attn.__dict__.pop(_HELD, None)
    _LOGGER.warning(
        "aklr Muse Spark: an attention layer's projections or their weights were replaced since they were "
        "gathered; its token-sharded steps keep vLLM's all-gather and reduce-scatter"
    )
    return False


def _drop(model, why: str) -> None:
    dropped = [layer.self_attn.__dict__.pop(_HELD, None) for layer in getattr(model, "layers", ())]
    if any(held is not None for held in dropped):
        _LOGGER.warning(
            "aklr Muse Spark: the other ranks' attention weights are dropped (%s); the token-sharded attention "
            "keeps its all-gather and reduce-scatter",
            why,
        )


def _projected(layer, weight: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``x`` through ``layer``'s own GEMM (vLLM's linear method) with ``weight``, every rank's weights of it."""
    return layer.quant_method.apply(SimpleNamespace(weight=weight), x, None)


def _gated(vllm, attn, heads: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """The attention's output [rows, heads * head_dim] through its gated O-norm, as ``MuseSparkAttention.back``
    hands it to ``o_proj``; of this rank's heads, or of every rank's. vLLM's kernel writes the result over
    ``heads``."""
    shape = (-1, heads.shape[1] // attn.head_dim, attn.head_dim)
    gated = vllm.rms_norm_gated(
        heads.reshape(shape), gate.reshape(shape), None, None, "sigmoid", eps=attn.rms_norm_eps
    )
    return gated.reshape(heads.shape)


def _check_rows(first: int, last: int) -> list[int]:
    """The row counts of the check: ``first``, one the ranks do not divide, and the quarters up to ``last``, where
    a rank multiplies the most rows."""
    counts = {first, min(first + _CHECK_ODD_ROWS, last)}
    counts |= {first + (last - first) * step // _CHECK_STEPS for step in range(1, _CHECK_STEPS + 1)}
    return sorted(counts)


def _pattern(shape: tuple[int, int], device, salt: int = 0) -> torch.Tensor:
    """bf16 rows of the check's own, the same on every rank for the same ``salt``: values in [-1, 1) from the row
    and column indices."""
    row = torch.arange(shape[0], device=device, dtype=torch.int64)[:, None]
    column = torch.arange(shape[1], device=device, dtype=torch.int64)[None, :]
    mixed = (row * 2654435761 + column * 40503 + salt * 7919 + 12345) % 65521
    return (mixed.to(torch.float32) / 32760.5 - 1.0).to(torch.bfloat16)


def _same(ours: torch.Tensor, theirs: torch.Tensor) -> bool:
    """Whether ``ours`` is ``theirs`` within bf16 roundings (2**-7 of each value plus 2**-5 of its row's rms), a
    block of rows at a time, in float64 (the squares of bf16 values overflow float32, which would make the bound
    infinite and anything agree). A value that is not finite on either side does not agree."""
    if ours.shape != theirs.shape:
        return False
    for start in range(0, ours.shape[0], _CHECK_BLOCK):
        a, b = ours[start : start + _CHECK_BLOCK].double(), theirs[start : start + _CHECK_BLOCK].double()
        if not (a.isfinite().all() and b.isfinite().all()):
            return False
        bound = 2.0**-7 * b.abs() + 2.0**-5 * b.square().mean(-1, keepdim=True).sqrt()
        if not ((a - b).abs() <= bound).all():
            return False
    return True


def _verified(attns: list, tp, first: int, last: int) -> bool:
    """Whether every rank's check of the held weights agreed; where one's did not, they are dropped on all."""
    from vllm.distributed import tensor_model_parallel_all_reduce

    vllm, usp = sys.modules[_MODEL], sys.modules[_ULYSSES]
    device = attns[0].qkv_proj.weight.device
    failed: list[str] = []
    with torch.inference_mode():
        for n in _check_rows(first, last):
            shard = vllm.TokenShard(n)
            # the layers' input, the same on every rank, and this rank's heads' output
            x = _pattern((n, attns[0].qkv_proj.weight.shape[1]), device)
            heads = _pattern((n, attns[0].q_size), device, salt=1 + 97 * tp.rank_in_group)
            mine = shard.local(x)
            for idx, attn in enumerate(attns):
                # a rank whose check has failed still runs the collectives: the others wait for its rows
                held = attn.__dict__[_HELD]
                split = attn.q_size + 2 * attn.kv_size
                theirs, _ = attn.qkv_proj(x)
                projected = _projected(attn.qkv_proj, held.qkvg, mine)
                ours = usp.a2a_tokens_to_heads(projected[:, : held.world * split], split, shard)
                if not failed and not _same(ours, theirs[:, :split]):
                    failed.append(f"QKV of layer {idx} at {n} rows")
                # vLLM's gated O-norm writes over its input: a copy, the heads are every layer's and both sides'
                partial, _ = attn.o_proj(_gated(vllm, attn, heads.clone(), theirs[:, split:]))
                # the float32 sum of the ranks' partials, rounded once
                summed = shard.local(tensor_model_parallel_all_reduce(partial.float()).to(partial.dtype))
                gate = projected[:, held.world * split :]
                ours = _projected(
                    attn.o_proj, held.o, _gated(vllm, attn, usp.a2a_heads_to_tokens(heads, shard), gate)
                )
                if not failed and not _same(ours, summed):
                    failed.append(f"the gate and o_proj of layer {idx} at {n} rows")
    if ranks.all_ranks(not failed, tp.cpu_group):
        _LOGGER.warning(
            "aklr Muse Spark: every rank's QKV, O-gate and o_proj weights are held for the attention of token-sharded "
            "steps of %d to %d rows: %.1f GiB on this rank",
            first,
            last,
            sum(attn.__dict__[_HELD].nbytes for attn in attns) / 2**30,
        )
        return True
    for attn in attns:
        attn.__dict__.pop(_HELD, None)
    _LOGGER.warning(
        "aklr Muse Spark: the attention with every rank's weights differs from vLLM's (here: %s); the weights are "
        "dropped and the token-sharded attention keeps its all-gather and reduce-scatter",
        failed[0] if failed else "on another rank",
    )
    return False
