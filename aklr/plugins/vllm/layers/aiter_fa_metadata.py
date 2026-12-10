# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The metadata vLLM's ROCm AITER flash-attention backend builds for a batch with prompt rows, without its wait for
the device (``AiterFlashAttentionMetadataBuilder.build``).

For a batch with prefill or extend (chunked prefill) rows, vLLM's build copies the batch's sequence lengths to the
host (``common_attn_metadata.seq_lens.cpu()``) and reads the copy on those rows alone (``seq_lens[num_decodes:]``:
the prefill, extend and KV-sharing metadata). The copy waits for everything the device has queued. Under async
scheduling the host launches a step while the device still runs the one before; this copy makes it wait for that
step to end, and a step the host launches more slowly than the device runs it (an eager step of a few hundred rows)
then starts from an idle host. Muse Spark at 48 requests (vLLM 0.34.0, TP8, MI355X): the 752-row step after each
8192-row prompt chunk waited 53 ms (median) in this copy, then took 86 ms to launch for 46 ms of kernels.

On those rows the lengths are on the host already: vLLM documents ``seq_lens_cpu_upper_bound`` as precise for
prefill rows (its own ``split_decodes_prefills_and_extends`` tells prefills from extends by it), and the runner says
which rows those are (``is_prefilling``: the request is still in its prompt, so it carries no draft tokens). The
route runs vLLM's build on the same metadata with ``seq_lens`` replaced by that bound, whose ``.cpu()`` is free.
Elsewhere build reads ``seq_lens`` to hand it on to the metadata (which gets the device tensor back), for an extend
sum it does not use, and for the sliding-window table of one-row decodes, a batch the route leaves to vLLM.

The route takes a batch only when every row past the decodes is longer than the builder's
``reorder_batch_threshold`` and is one the runner reports as prefilling. That leaves to vLLM, besides batches with
no prompt row:

- the batches vLLM makes up for warm-up, profiling and graph capture (``InputBatch.make_dummy``), whose rows are no
  request's and are not reported as prefilling;
- a speculator's builder (the draft model's attention, the same builder class): its bound is the target's plus the
  draft step, and it reports no row as prefilling;
- a batch that is not in vLLM's order (decodes first), or whose bound is absent or is not a host tensor of the
  lengths' shape and dtype;
- a batch with decodes on a builder that maps the decodes' lengths for its GQA verify kernels (vLLM 0.35.0), from
  the device lengths, which the bound would not give.

This is a route with no op behind it: it changes when the host waits, not what is computed. Each builder's first
batch the route can take is checked: vLLM's copy, once, against the bound on the prompt rows; a difference turns
the route off for that builder. A made-up batch never stands in for that check: vLLM fills both of its tensors from
the same host numbers, so it could not show a difference. The check is of that one batch; from then on the route
rests on vLLM's statement that the bound is precise on prefill rows. ``AKLR_DISABLE=vllm_aiter_fa_host_seq_lens@1.0``
turns the route off (it has no contract: the id names it for that alone)."""

from __future__ import annotations

import logging

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route

__all__ = ["ROUTE_ID", "host_seq_lens"]
_LOGGER = logging.getLogger(__name__)
# what AKLR_DISABLE names the route by
ROUTE_ID = "vllm_aiter_fa_host_seq_lens@1.0"
# set on a builder at the first batch the route can take: whether vLLM's copy was the host bound on its prompt rows
_CHECKED = "_aklr_host_seq_lens_checked"


def host_seq_lens(meta, threshold: int | None) -> tuple[torch.Tensor, int] | None:
    """(the batch's sequence lengths on the host, exact on every row past the decodes; the number of decodes) for a
    batch vLLM reordered (decodes first) whose rows past the decodes are all prompt rows of prefilling requests, or
    None where build makes no copy or the route leaves the batch to vLLM."""
    seq_lens = meta.seq_lens
    host = getattr(meta, "seq_lens_cpu_upper_bound", None)
    if threshold is None or host is None or meta.max_query_len <= threshold:
        return None
    if host.device.type != "cpu" or host.dtype != seq_lens.dtype or host.shape != seq_lens.shape:
        return None
    starts = meta.query_start_loc_cpu
    if len(seq_lens.shape) != 1 or starts.shape != (seq_lens.shape[0] + 1,):
        return None
    prompt = (starts[1:] - starts[:-1]) > threshold
    if not bool(prompt.any()):
        return None
    num_decodes = int(prompt.int().argmax())
    # the rows build reads the lengths of are the ones past the first long row: each must be a prompt row of a
    # request the runner reports as prefilling, the rows vLLM documents the bound as precise on. A batch out of
    # vLLM's order, a made-up batch and a speculator's batch (no row reported) fail this
    prefilling = getattr(meta, "is_prefilling", None)
    if (
        prefilling is None
        or prefilling.device.type != "cpu"
        or prefilling.dtype != torch.bool
        or prefilling.shape != seq_lens.shape
        or not bool((prompt & prefilling)[num_decodes:].all())
    ):
        return None
    # one-row decodes: build trims their sliding-window block table from the device lengths
    if num_decodes and int((starts[1 : num_decodes + 1] - starts[:num_decodes]).max()) == 1:
        return None
    return host, num_decodes


def _maps_verify(builder) -> bool:
    """Whether vLLM 0.35.0's build maps the decodes' device lengths for its GQA verify kernels
    (``rocm_gqa_verify.verify_map`` on ``seq_lens[:num_decodes]``), which the host bound, a decode's assuming every
    draft accepted, would not give."""
    return (
        getattr(builder, "_verify_map_buffers", None) is not None
        and getattr(builder, "_verify_kv_heads", None) is not None
    )


@vllm_route(
    "vllm.v1.worker.utils.AttentionGroup.build_metadata",
    "vllm.v1.attention.backends.rocm_aiter_fa.AiterFlashAttentionMetadataBuilder.build",
    versions=("0.35.0",),
)
def _build(self, common_prefix_len, common_attn_metadata, fast_build=False):
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    checked = getattr(self, _CHECKED, None)
    if checked is False:
        return FallbackReason.INACCURATE
    meta = common_attn_metadata
    found = host_seq_lens(meta, self.reorder_batch_threshold)
    if found is None or torch.cuda.is_current_stream_capturing():
        return FallbackReason.OUT_OF_CONTRACT
    host, num_decodes = found
    if num_decodes and _maps_verify(self):
        return FallbackReason.OUT_OF_CONTRACT
    if checked is None:
        copy = meta.seq_lens.cpu()  # vLLM's copy, this once
        same = torch.equal(copy[num_decodes:], host[num_decodes:])
        setattr(self, _CHECKED, same)
        if not same:
            _LOGGER.warning(
                "aklr AITER FA metadata: vLLM's seq_lens.cpu() differs from seq_lens_cpu_upper_bound on the prompt "
                "rows of a %d-token batch; this builder keeps vLLM's copy",
                meta.num_actual_tokens,
            )
            return FallbackReason.INACCURATE
    out = original(_build)(self, common_prefix_len, meta.replace(seq_lens=host), fast_build)
    out.seq_lens = meta.seq_lens
    return out
